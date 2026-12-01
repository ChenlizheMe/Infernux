"""Built GPU model programs on the common artifact, Kernel and FIFO runtime."""
import hashlib
import json

from infernux import compute
from infernux._compiler.gpu_artifact import _encode_artifact, _read_artifact_payload
from ._programs import ProgramSource, _key


_SPECIALIZED_PLAN = "specialized-v1"


def _forward(program):
    values = [value for value in program._sealed_artifacts.values() if value.autodiff_mode == "none"]
    if not values or len({value.target for value in values}) != len(values):
        raise ValueError("NN program requires one fixed forward argument contract per target")
    return values[0]


def _bind_family(program, variants, count):
    whole = _forward(program)
    contract = whole.continuation
    if whole.native_dispatch:
        if variants or count is not None or not contract.output_parameters:
            raise ValueError("GPU native-dispatch program has invalid continuation metadata")
        program._inner_variants = {}
        return
    expected = set() if count is None else {"initial", "final"} | ({"resume"} if count > 2 else set())
    if (not contract.eligible or contract.inner_range is not None or not contract.output_parameters
            or contract.output_parameters != contract.fully_written_output_parameters
            or set(variants) != expected):
        raise ValueError("GPU model program has an incomplete continuation family")
    arity = len(whole.argument_layout["parameters"]) - 2
    prefix = [row["kind"] for row in whole.argument_layout["parameters"][:arity]]
    for kind, child in variants.items():
        artifact = _forward(child)
        proof, control = artifact.continuation, artifact.continuation.inner_range
        layouts = artifact.argument_layout["parameters"]
        if (control is None or (control.kind, control.count, control.begin_parameter, control.end_parameter)
                != (kind, count, arity+2, arity+3) or artifact.domain_parameter != whole.domain_parameter
                or len(layouts) != arity+6 or [row["kind"] for row in layouts[:arity]] != prefix
                or [row["kind"] for row in layouts[arity:arity+4]]
                != ["external_buffer", "external_buffer", "int32", "int32"]):
            raise ValueError("GPU model continuation layout differs from its whole program")
        outputs = contract.output_parameters if kind == "final" else (arity+1,)
        if (proof.output_parameters != outputs or proof.fully_written_output_parameters != outputs
                or set(proof.input_parameters) - {arity} - set(contract.input_parameters)):
            raise ValueError("GPU model continuation resource roles differ from its whole program")
    program._inner_variants = variants


def _cross_target_arguments(artifact, parameters):
    from infernux.engine.build.compute_aot import _gpu_buffer_descriptor

    arguments = [
        _gpu_buffer_descriptor((1,) * item[2], item[1]) if item[0] == "buffer"
        else (0 if item[0] == "int32" else 0.0)
        for item in parameters
    ]
    if artifact.explicit_dispatch:
        arguments[-3:] = [1, 1, 1]
    if (control := artifact.continuation.inner_range) is not None:
        begin, end = {
            "initial": (0, 1),
            "resume": (1, 2),
            "final": (control.count - 1, control.count),
        }[control.kind]
        arguments[control.begin_parameter] = begin
        arguments[control.end_parameter] = end
    return tuple(arguments)


def build(programs, *, targets=None):
    """Collect actual prepared roles; no source recapture or native submission."""
    from ._primitives import program_family, inner_range

    entries, declarations, files, recipes = {}, {}, {}, {}
    seen_targets = set()
    extra_targets = None if targets is None else tuple(dict.fromkeys(targets))
    if extra_targets is not None:
        if not extra_targets or any(t not in ("spirv", "wgsl") for t in extra_targets):
            raise ValueError("GPU bake targets must be a non-empty sequence of 'spirv' and/or 'wgsl'")
    for program in programs:
        for variant in program_family(program):
            roles = {}
            for _exec_key, executable in list(variant._executables.items()):
                artifact = executable.artifact
                if extra_targets is None or artifact.target in extra_targets:
                    seen_targets.add(artifact.target)
                    payload = _encode_artifact(artifact, executable.specialization)
                    identity = hashlib.sha256(payload).hexdigest()
                    path = "programs/"+identity+".inxgpu"
                    entries[identity] = dict(identity=identity, path=path, bytes=len(payload))
                    files[path] = payload
                    previous = roles.setdefault(executable.specialization, identity)
                    if previous != identity:
                        raise ValueError("GPU program contains ambiguous compiled specializations")
                if extra_targets is not None:
                    spec_record = json.loads(executable.specialization)
                    for req_target in extra_targets:
                        if req_target == artifact.target:
                            continue
                        alt_spec_record = dict(spec_record, target=req_target)
                        alt_spec = json.dumps(alt_spec_record, sort_keys=True, separators=(",", ":"))
                        if alt_spec in roles:
                            continue
                        alt_artifact = variant._compile_artifact(
                            _cross_target_arguments(artifact, spec_record["parameters"]),
                            None,
                            spec_record["autodiff_mode"],
                            tuple(spec_record["gradient_parameters"]),
                            req_target,
                        )
                        seen_targets.add(req_target)
                        alt_payload = _encode_artifact(alt_artifact, alt_spec)
                        alt_id = hashlib.sha256(alt_payload).hexdigest()
                        alt_path = "programs/" + alt_id + ".inxgpu"
                        entries[alt_id] = dict(identity=alt_id, path=alt_path, bytes=len(alt_payload))
                        files[alt_path] = alt_payload
                        roles[alt_spec] = alt_id
            if not roles or not any(executable.artifact.autodiff_mode == "none" for executable in variant._executables.values()):
                raise RuntimeError("complete GPU cold preparation before building the model")
            declarations[variant] = roles
        control = inner_range(program)
        key = _key(program._nn_recipe)
        row = dict(recipe=program._nn_recipe, roles=declarations[program],
                   variants={kind:declarations[value] for kind,value in program._inner_variants.items()},
                   inner_count=None if control is None else control.count)
        if key not in recipes:
            recipes[key] = row
            continue
        previous = recipes[key]
        if previous['inner_count'] != row['inner_count'] or previous['variants'].keys() != row['variants'].keys():
            raise ValueError("GPU model recipe has conflicting continuation layouts")
        # One occurrence may need local AD while another is stopped. They
        # share the recipe's forward role; collect the actual role closure.
        for old, new in ((previous['roles'], row['roles']),
                         *((previous['variants'][kind], values) for kind, values in row['variants'].items())):
            for specialization, identity in new.items():
                if specialization in old and old[specialization] != identity:
                    raise ValueError("GPU model recipe has ambiguous compiled specializations")
                old[specialization] = identity
    rows = [dict(row, roles=tuple(row['roles'].values()),
                 variants={kind:tuple(roles.values()) for kind,roles in row['variants'].items()})
            for row in recipes.values()]
    record = dict(device="gpu", static_plan=_SPECIALIZED_PLAN, entries=list(entries.values()), recipes=rows)
    if len(seen_targets) == 1:
        record["target"] = next(iter(seen_targets))
    return record, tuple(files.items())


class GpuProgramSource(ProgramSource):
    def __init__(self, record):
        super().__init__(record)
        plan = record.get("static_plan")
        if plan not in (None, _SPECIALIZED_PLAN):
            raise ValueError(f"unknown baked GPU Plan ABI: {plan!r}")
        # Early GPU assets contain the WorkItem graph only. Assets produced
        # before the ABI field was added can also declare static Slang recipes.
        self.specialized_plan = plan == _SPECIALIZED_PLAN or any(
            row["recipe"]["operation"] == "inline_slang" for row in record["recipes"]
        )
        self.artifacts = {}
        self._bind_index = 0

    def find_inline_kernel(self, name: str, domain: str | None, constants: dict[str, int] | None,
                           complete_writes: tuple[str, ...]) -> compute.Kernel | None:
        recipe = {
            "operation": "inline_slang",
            "name": name,
            "entry_point": "main",
            "domain": domain,
            "constants": {} if constants is None else constants,
            "complete_writes": list(complete_writes),
            "device": "gpu",
        }
        return self.programs.get(_key(recipe))

    def declare_step(self):
        if self._recipe_index == len(self.record["recipes"]):
            return True
        row = self.record["recipes"][self._recipe_index]
        self._check_recipe(row)
        for roles in (row["roles"], *row["variants"].values()):
            if len(set(roles)) != len(roles) or any(i not in self._identities for i in roles):
                raise ValueError("GPU model recipe has duplicate or absent program roles")
        self._recipe_index += 1
        return False

    def decode_entry(self, row, payload):
        """Decode one program from the already checked model container."""
        if len(payload) != row["bytes"]:
            raise ValueError("GPU model program size differs from its catalogue")
        header, artifact = _read_artifact_payload(payload, path=row["path"])
        target = self.record.get("target")
        if target is not None and artifact.target != target:
            raise ValueError("GPU model program target differs from its catalogue")
        self.artifacts[row["identity"]] = header["specialization"], artifact

    def _declaration(self, roles, operation):
        values = dict(self.artifacts[identity] for identity in roles)
        if len(values) != len(roles):
            raise ValueError("GPU model has duplicate program specializations")
        result = compute.Kernel._from_artifacts(values, operation)
        artifact = _forward(result)
        result._work_layout = artifact.domain_parameter, artifact.continuation.inner_range
        result._work_access = artifact.continuation.input_parameters, artifact.continuation.output_parameters
        return result

    def bind_step(self):
        if self._bind_index == len(self.record["recipes"]):
            return True
        row = self.record["recipes"][self._bind_index]
        operation = row["recipe"]["operation"]
        program = self._declaration(row["roles"], operation)
        variants = {kind: self._declaration(roles, operation) for kind, roles in row["variants"].items()}
        _bind_family(program, variants, row["inner_count"])
        program._nn_recipe = row["recipe"]
        self.programs[_key(row["recipe"])] = program
        self._bind_index += 1
        return False

    @property
    def native_blocks(self):
        # Retained target code, including partially decoded input. Kernels
        # borrow these same immutable tasks; they do not create driver pipelines.
        return tuple({("gpu-code", id(task)): len(task)
                      for _, artifact in self.artifacts.values() for task in artifact.tasks}.items())

    def stage(self):
        files = []
        targets = set()
        for row in self.record["entries"]:
            specialization, artifact = self.artifacts[row["identity"]]
            targets.add(artifact.target)
            payload = _encode_artifact(artifact, specialization)
            files.append((row["path"], payload))
        record = dict(self.record, target=next(iter(targets))) if len(targets) == 1 else self.record
        return record, tuple(files)

    def _discard_unpublished(self):
        for program in self.programs.values():
            for declaration in (program, *program._inner_variants.values()):
                declaration._release_engine_resources()
                declaration._sealed_artifacts.clear()
        self.programs.clear()
        self.artifacts.clear()

    def _publish(self):
        pass  # No OS module or prepared driver pipeline is created by this source.
