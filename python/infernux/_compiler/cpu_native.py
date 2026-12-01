"""Cold native-code production from the existing proved CPU range entries."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from infernux.cpu_programs import _library_path, library_directory, library_filename, native_cpu_target, stage_library


def _object(program, symbol):
    from llvmlite import binding as llvm

    entry = program._native_entry()
    module = llvm.parse_assembly(entry.inspect_llvm())
    module.get_function(entry.native_name).name = symbol
    for function in module.functions:
        if not function.is_declaration and function.name != symbol:
            function.linkage = "internal"
    for value in module.global_variables:
        if not value.is_declaration and not value.name.startswith("llvm."):
            value.linkage = "internal"
    machine = llvm.Target.from_triple(module.triple).create_target_machine(
        cpu="x86-64", features="", reloc="pic", codemodel="small")
    module.data_layout = str(machine.target_data)
    # Optimize the complete standalone call graph after internalization. Merely
    # removing unused globals leaves exception adapters whose callees cannot
    # raise, retaining Python references in otherwise self-contained row code.
    with llvm.create_pipeline_tuning_options(speed_level=2) as tuning:
        with llvm.create_pass_builder(machine, tuning) as builder:
            with builder.getModulePassManager() as passes:
                passes.run(module, builder)
    module.verify()
    # A JIT pointer or Python/NRT dependency cannot become a standalone entry.
    if re.search(r"\binttoptr\b", str(module)) or any(value.is_declaration for value in module.global_variables):
        raise TypeError("CPU program retains a process-local reference")
    # The native linker resolves the actual CRT dependencies. Do not keep a
    # second, partial math-symbol whitelist that rejects valid emitted code.
    return machine.emit_object(module)


def _build_environment(target, scratch):
    environment = dict(os.environ)
    if target == "windows-x86_64":
        from infernux.engine.nuitka_builder import _ensure_windows_msvc_environment

        environment.update(TEMP=str(scratch), TMP=str(scratch))
        return _ensure_windows_msvc_environment(environment)
    return environment


def _link(output, target, objects, symbols, environment):
    creationflags = 0
    if target == "windows-x86_64":
        linker = shutil.which("link.exe", path=environment["PATH"])
        if linker is None:
            raise RuntimeError("native CPU production requires the configured MSVC linker")
        exports = ["/EXPORT:" + symbol for symbol in symbols]
        arguments = [linker, "/nologo", "/DLL", "/NOENTRY", "/NODEFAULTLIB", "/MACHINE:X64", "/Brepro",
                     "/OUT:" + str(output), *exports, *objects, "ucrt.lib", "libvcruntime.lib", "libcmt.lib"]
        creationflags = subprocess.CREATE_NO_WINDOW
    else:
        linker = shutil.which("cc")
        if linker is None:
            raise RuntimeError("native CPU production requires a Linux C toolchain")
        arguments = [linker, "-shared", "-nostartfiles", "-Wl,-z,defs", "-o", str(output), *objects, "-lm"]
    completed = subprocess.run(arguments, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               creationflags=creationflags)
    if completed.returncode:
        raise RuntimeError("native CPU link failed:\n" + completed.stdout.decode("utf-8", errors="replace"))


def _compile_c99_shared(output: Path, target: str, source: str, symbols: list[str], scratch: Path) -> None:
    c_path = scratch / "inx_cpu_aot.c"
    c_path.write_text(source, encoding="utf-8")
    environment, creationflags = _build_environment(target, scratch), 0
    if target == "windows-x86_64":
        cl = shutil.which("cl.exe", path=environment.get("PATH"))
        if cl is None:
            raise RuntimeError("C99 native CPU production requires MSVC cl.exe")
        obj_path = scratch / "inx_cpu_aot.obj"
        creationflags = subprocess.CREATE_NO_WINDOW
        comp = subprocess.run(
            [cl, "/nologo", "/O2", "/fp:fast", "/GS-", "/Brepro", "/c", str(c_path), "/Fo" + str(obj_path)],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        if comp.returncode:
            raise RuntimeError("C99 CPU compile failed:\n" + comp.stdout.decode("utf-8", errors="replace"))
        _link(output, target, [str(obj_path)], symbols, environment)
        return

    if target in ("android-arm64", "android-x86_64"):
        ndk = environment.get("ANDROID_NDK_HOME") or environment.get("ANDROID_NDK_ROOT") or ""
        triple = "aarch64-linux-android24" if target == "android-arm64" else "x86_64-linux-android24"
        clang = shutil.which(f"{triple}-clang")
        if clang is None and ndk:
            for host_dir in ("linux-x86_64", "windows-x86_64", "darwin-x86_64"):
                cand = Path(ndk) / "toolchains/llvm/prebuilt" / host_dir / "bin" / (
                    f"{triple}-clang.cmd" if os.name == "nt" else f"{triple}-clang"
                )
                if cand.exists():
                    clang = str(cand)
                    break
        if clang is None:
            raise RuntimeError(f"Android CPU AOT for {target} requires ANDROID_NDK_HOME with {triple}-clang")
        args = [clang, "-O3", "-ffast-math", "-fPIC", "-shared", "-o", str(output), str(c_path), "-lm"]
    elif target in ("macos-arm64", "macos-x86_64"):
        cc = shutil.which("clang") or shutil.which("cc")
        if cc is None:
            raise RuntimeError(f"macOS CPU AOT for {target} requires clang/cc")
        arch = "arm64" if target == "macos-arm64" else "x86_64"
        args = [cc, "-arch", arch, "-O3", "-ffast-math", "-dynamiclib", "-o", str(output), str(c_path), "-lm"]
    elif target == "wasm32":
        sdk = environment.get("INFERNUX_EMSDK_ROOT") or environment.get("EMSDK")
        search = environment.get("PATH", os.defpath)
        if sdk:
            search = os.pathsep.join((str(Path(sdk) / "upstream/emscripten"), search))
        emcc = shutil.which("emcc", path=search)
        if emcc is None:
            raise RuntimeError("Web CPU Work requires the Player's Emscripten SDK. Set INFERNUX_EMSDK_ROOT or activate emsdk.")
        exports = ",".join(f'"_{symbol}"' for symbol in symbols)
        args = [
            emcc,
            "-O3",
            "-ffast-math",
            "-msimd128",
            "-sSIDE_MODULE=2",
            f"-sEXPORTED_FUNCTIONS=[{exports}]",
            "-o",
            str(output),
            str(c_path),
        ]
    else:
        cc = shutil.which("clang") or shutil.which("cc")
        if cc is None:
            raise RuntimeError(f"native CPU production for {target} requires a C toolchain")
        args = [cc, "-O3", "-ffast-math", "-fPIC", "-shared", "-Wl,-z,defs", "-o", str(output), str(c_path), "-lm"]

    completed = subprocess.run(
        args, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=creationflags
    )
    if completed.returncode:
        raise RuntimeError("C99 native CPU build failed:\n" + completed.stdout.decode("utf-8", errors="replace"))


def prepare_work_program(function, params, *, receiver_fields=None):
    """Prove a persistent CPU entry without compiling or warming a Python JIT."""
    from infernux.cpu_execution import CpuRangeProgram
    from infernux.jit import _cpu_work_item_identity, _prepare_cpu_work_item

    item, _, hir, plan, kinds = _prepare_cpu_work_item(
        function, params, receiver_fields=receiver_fields, _allow_portable_fallback=True)
    names = tuple(argument.arg for argument in (*item.definition.args.posonlyargs, *item.definition.args.args))
    program = CpuRangeProgram(names, kinds, item.domain_parameter, plan)
    program._work_item = item
    program._work_source_path = function.__code__.co_filename
    program.hir = hir
    program.cost_identity = _cpu_work_item_identity(item, kinds)
    # Validate the actual typed layouts/extent/alias contract at the cold edge.
    program._bind(params)
    return program


def _cooked_work_library(identities, target):
    """Resolve one exact prepared closure from the Player's sealed catalogue."""
    from infernux.application import Application
    from infernux.engine.platform_player_bootstrap import read_project_json

    root = Application.data_path()
    if not root:
        raise RuntimeError("Cooked CPU Work requires the Player data root")
    directory = Path(root) / "Library/Artifacts/Compute/CPU"
    try:
        manifest = read_project_json(directory / "WorkManifest.json")
    except FileNotFoundError as error:
        raise RuntimeError("CPU Work was not cooked for this Player. Prepare the CPU Work in the Editor and build again.") from error
    if (not isinstance(manifest, dict) or type(manifest.get("version")) is not int
            or manifest["version"] != 1 or manifest.get("target") != target
            or not isinstance(manifest.get("modules"), dict)):
        raise RuntimeError(f"Cooked CPU Work catalogue is invalid or does not target {target!r}")
    record = manifest["modules"].get(",".join(identities))
    if record is None:
        raise RuntimeError("CPU Work has no cooked module for its exact prepared program identities")
    if (not isinstance(record, dict) or record.get("target") != target
            or type(record.get("bytes")) is not int or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
        raise RuntimeError("Cooked CPU Work library record is invalid")
    try:
        source = _library_path(directory / "Native", record)
        destination = _library_path(library_directory(root), record)
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Cooked CPU Work library filename differs from its code identity") from error
    return record, source, destination


def build_work_module(programs):
    """Load durable native code for the common CpuRangeRecipe call signature."""
    from infernux import lib
    from infernux.application import Application
    programs = tuple(programs)
    target = "wasm32" if sys.platform == "emscripten" else native_cpu_target()
    if target is None:
        raise RuntimeError("Native CPU Work has no executable backend on this target")
    engine = Application._current_engine()
    session = engine._runtime_world_session if engine is not None else None
    cache = session._cpu_work_modules if session is not None else None
    key = tuple(sorted({program.cost_identity for program in programs}))
    if cache is not None and key in cache:
        return cache[key]
    player = Application.is_player()
    if player:
        library, path, destination = _cooked_work_library(key, target)
    else:
        from .cache import compiler_cache_root
        from infernux.engine.build.cpu_work_aot import record_cpu_work

        record, files = build(programs, compiler_cache_root(), backend="c99", retain_source=True)
        library, path = record["library"], files[0][1]
        destination = path
    # The common verifier returns a real open-file lease; metadata fabricated
    # in Python cannot substitute for the bytes inspected by NativeModule.
    # FileInput also streams mounted VFS entries; only executable code is
    # materialized into the normal persistent native-program cache.
    verified = lib._Infernux._copy_file_verified(os.fspath(path), os.fspath(destination), library["sha256"])
    module = lib._Infernux._NativeModule.load(verified, ["inx_cpu_" + identity for identity in key])
    try:
        module.publish()
    except BaseException:
        module.discard_unpublished()
        raise
    if not player:
        record_cpu_work(programs, library, path, record["source"])
    if cache is not None:
        cache[key] = module
    return module


def build_work_library(source, symbols, directory, *, target):
    """Compile a prepared project Work translation unit for the Player target."""
    with ExitStack() as cleanup:
        scratch = _build_scratch(cleanup, directory)
        output = scratch / library_filename(target, "build")
        _compile_c99_shared(output, target, source, symbols, scratch)
        return _publish_build(output, directory, target)


def _build_scratch(cleanup, directory):
    directory.mkdir(parents=True, exist_ok=True)
    scratch = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="nn-build-", dir=directory)))
    if os.name == "nt":
        from infernux.engine.nuitka_builder import _remove_windows_build_alias, _windows_ascii_build_alias

        alias = _windows_ascii_build_alias(str(scratch))
        cleanup.callback(_remove_windows_build_alias, alias)
        if alias:
            return Path(alias)
    return scratch


def _publish_build(output, directory, target):
    with output.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    filename = library_filename(target, digest)
    record = dict(target=target, file=filename, sha256=digest, bytes=output.stat().st_size)
    return record, stage_library(output, directory, record)


def build(programs, directory, *, target=None, backend="auto", retain_source=False):
    """Build the declared whole/continuation closure for ``target`` (defaults to current host)."""
    from infernux._work import program_family
    from infernux.engine.project_context import get_project_root
    from infernux._compiler.cache import compiler_cache_root

    host_target = native_cpu_target()
    target = host_target if target is None else target
    if target is None:
        raise RuntimeError("native CPU production is unavailable for this host")
    if backend not in ("auto", "llvm", "c99"):
        raise ValueError("CPU AOT backend must be 'auto', 'llvm', or 'c99'")
    use_llvm = False
    if backend in ("auto", "llvm") and target == host_target and target in ("windows-x86_64", "linux-x86_64"):
        try:
            import llvmlite.binding  # noqa: F401
            use_llvm = all(getattr(p, "_compiled", None) is not None for p in programs)
        except ImportError:
            if backend == "llvm":
                raise
            use_llvm = False
    elif backend == "llvm":
        raise ValueError(f"LLVM object backend supports host x86_64 targets; use backend='c99' for {target!r}")

    directory = library_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    project = get_project_root()
    scratch_root = directory if project is None else compiler_cache_root() / "CPU" / "Native"
    entries, recipes = {}, {}
    for program in programs:
        for variant in program_family(program):
            identity = variant.cost_identity
            entries[identity] = variant
        if hasattr(program, "_nn_recipe"):
            recipes[program.cost_identity] = dict(recipe=program._nn_recipe, whole=program.cost_identity,
                variants={kind: value.cost_identity for kind, value in program._inner_variants.items()})
    record = dict(device="cpu", entries=[], recipes=list(recipes.values()))
    with ExitStack() as cleanup:
        scratch = _build_scratch(cleanup, scratch_root)
        output = scratch / library_filename(target, "build")
        if use_llvm:
            objects = []
            extension = ".obj" if target == "windows-x86_64" else ".o"
            for identity, program in sorted(entries.items()):
                symbol = "inx_cpu_" + identity
                path = scratch / (identity + extension)
                path.write_bytes(_object(program, symbol))
                objects.append(str(path))
                record["entries"].append(dict(identity=identity, symbol=symbol,
                    parameter_names=program.parameter_names, parameter_kinds=program.parameter_kinds,
                    domain_parameter=program.domain_parameter, continuation=asdict(program.continuation_plan)))
            _link(output, target, objects, [entry["symbol"] for entry in record["entries"]],
                  _build_environment(target, scratch))
        else:
            from .cpu_c99 import emit_c99_translation_unit

            ordered_c99 = []
            for identity, program in sorted(entries.items()):
                symbol = "inx_cpu_" + identity
                ordered_c99.append((symbol, program))
                record["entries"].append(dict(identity=identity, symbol=symbol,
                    parameter_names=program.parameter_names, parameter_kinds=program.parameter_kinds,
                    domain_parameter=program.domain_parameter, continuation=asdict(program.continuation_plan)))
            source = emit_c99_translation_unit(ordered_c99)
            _compile_c99_shared(output, target, source, [symbol for symbol, _ in ordered_c99], scratch)
            if retain_source:
                record["source"] = source
        record["library"], cached = _publish_build(output, directory, target)
    return record, (("programs/" + record["library"]["file"], str(cached)),)
