"""
File-system CRUD operations for the Project panel.

Functions accept the required state as explicit parameters so they don't
depend on ``ProjectPanel`` internals.
"""

import os
import json
import keyword
import re
import shutil
import time

from infernux._source_kinds import source_extension
from infernux.debug import Debug
from infernux.engine.asset_creation import AssetCreationResult
from infernux.engine.path_utils import (
    is_case_only_rename,
    is_path_within,
    path_key,
    relative_path,
    resolve_destination_path,
    resolved_path,
    same_path,
)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

SCRIPT_TEMPLATE = '''import infernux as inx


class {class_name}(inx.InxComponent):
    # speed: float = inx.serialized_field(default=5.0)

    def start(self) -> None:
        """Called before first update, after all awake() calls."""

    def update(self, delta_time: float) -> None:
        """Called every frame."""
'''

VERTEX_SHADER_TEMPLATE = '''import infernux.shader as shader


class {shader_id}(shader.vert):
    shader_id = "project/{file_stem}"
    offset = shader.material.vec3()

    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:
        vertex.position_os += self.offset
        return vertex
'''

FRAGMENT_SHADER_TEMPLATE = '''import infernux.shader as shader


class {shader_id}(shader.surface):
    shader_id = "project/{file_stem}"
    albedo_map = shader.material.texture_2d(label="基础贴图", inline="base_color", section="Surface Inputs")
    base_color = shader.material.color(label="颜色")
    metallic = shader.material.float(range=(0.0, 1.0), label="金属度")
    smoothness = shader.material.float(default=0.5, range=(0.0, 1.0), label="光滑度")
    albedo_map_st = shader.material.vec4(default=(1.0, 1.0, 0.0, 0.0), st=True)

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        uv = ctx.uv0 * self.albedo_map_st.xy + self.albedo_map_st.zw
        base = shader.sample(self.albedo_map, uv)
        return shader.SurfaceData(albedo=base.rgb * ctx.color * self.base_color.rgb,
                                  metallic=self.metallic, smoothness=self.smoothness,
                                  alpha=base.a * self.base_color.a)
'''

SHADER_LIBRARY_TEMPLATE = '''import infernux.shader as shader


def remap(value: float, source_range: shader.vec2, target_range: shader.vec2) -> float:
    """Map a scalar between explicit linear ranges."""
    weight = (value - source_range.x) / (source_range.y - source_range.x)
    return shader.lerp(target_range.x, target_range.y, weight)
'''

SHADING_MODEL_TEMPLATE = '''import infernux.shader as shader


class {shader_id}(shader.shadingmodel):
    shader_id = "project/shading/{file_stem}"
    lighting_contract = "unlit"

    def shade(self, surface: shader.SurfaceData, ctx: shader.ShadingContext) -> shader.vec3:
        return surface.albedo + surface.emission
'''

_SHADER_TEMPLATES = {"vert": VERTEX_SHADER_TEMPLATE, "frag": FRAGMENT_SHADER_TEMPLATE,
                     "shaderlib": SHADER_LIBRARY_TEMPLATE, "shadingmodel": SHADING_MODEL_TEMPLATE}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _document_text(document: dict) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_source_patch(path, before, after, *, write_scope):
    from infernux.core.document_store import read_document_text_snapshot, write_document_text

    current, state = read_document_text_snapshot(path)
    if current != before:
        raise RuntimeError(f"Asset rename source changed before its content patch: {path}")
    write_document_text(path, after, expected_file_state=state, write_scope=write_scope)


def _new_material_document(name: str) -> dict:
    from infernux.lib import InxMaterial

    document = InxMaterial.create_default_lit().serialize_document()
    document["name"] = name
    document["builtin"] = False
    # The built-in factory fixes its own render state. A new editable asset
    # inherits shader defaults until the user explicitly overrides a field.
    document.pop("renderStateOverrides", None)
    return document


def _asset_name_error(name: str) -> str:
    """Keep authored filenames portable between Windows and Unix checkouts."""
    if not name or name.startswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        return "Asset name must be a single portable filename"
    if name.endswith((" ", ".")):
        return "Asset name cannot end with a space or period"
    stem = name.split(".", 1)[0].upper()
    if stem in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        return "Asset name is reserved on Windows"
    return ""

def get_unique_name(current_path: str, base_name: str, extension: str = "") -> str:
    """Return a unique base name within the current directory.

    Include the extension when checking for collisions. Return the base name.
    """
    name = base_name + extension
    full_path = os.path.join(current_path, name)
    full_path_no_ext = os.path.join(current_path, base_name)

    if not os.path.exists(full_path) and not os.path.exists(full_path_no_ext):
        return base_name

    counter = 1
    while True:
        candidate = f"{base_name}{counter}"
        name_with_ext = candidate + extension
        fp = os.path.join(current_path, name_with_ext)
        fp_ne = os.path.join(current_path, candidate)
        if not os.path.exists(fp) and not os.path.exists(fp_ne):
            return candidate
        counter += 1
        if counter > 999:
            break
    return f"{base_name}{counter}"


def _split_asset_filename(name: str) -> tuple[str, str]:
    """Keep author-source compound suffixes intact while naming Project files."""
    # source_extension owns shader classification. Particle scripts are also
    # static programs, while that shared query intentionally reports .py.
    extension = ".particle.py" if name.casefold().endswith(".particle.py") else source_extension(name)
    extension = name[-len(extension):] if extension else ""
    return (name[:-len(extension)], extension) if extension else (name, "")


def plan_asset_paste(
    sources: list[str] | tuple[str, ...],
    destination_directory: str,
    *,
    cut: bool,
) -> list[tuple[str, str]]:
    """Plan exact non-conflicting paths for one atomic Project paste."""
    destination = resolved_path(destination_directory)
    if not destination or not os.path.isdir(destination):
        raise ValueError("asset paste destination must be an existing directory")

    candidates: list[str] = []
    seen: set[str] = set()
    for value in sources or ():
        source = resolved_path(str(value or ""))
        key = path_key(source)
        if not source or key in seen or not os.path.exists(source):
            continue
        seen.add(key)
        candidates.append(source)
    candidates.sort(key=lambda value: (len(path_key(value)), path_key(value)))

    roots: list[str] = []
    for candidate in candidates:
        if any(is_path_within(candidate, root, allow_root=True) for root in roots):
            continue
        roots.append(candidate)

    reserved: set[str] = set()
    result: list[tuple[str, str]] = []
    for source in roots:
        if os.path.isdir(source) and is_path_within(destination, source, allow_root=True):
            raise ValueError("cannot paste a directory into itself")

        name = os.path.basename(source)
        direct = os.path.join(destination, name)
        if cut and same_path(source, direct):
            continue

        if os.path.isdir(source):
            base, extension = name, ""
        else:
            base, extension = _split_asset_filename(name)

        counter = 0
        while True:
            candidate_base = base if counter == 0 else f"{base}{counter}"
            candidate = os.path.join(destination, candidate_base + extension)
            candidate_without_extension = os.path.join(destination, candidate_base)
            candidate_key = path_key(candidate)
            base_key = path_key(candidate_without_extension)
            if (
                candidate_key not in reserved
                and base_key not in reserved
                and not os.path.exists(candidate)
                and not os.path.exists(candidate_without_extension)
            ):
                break
            counter += 1
            if counter > 9999:
                raise RuntimeError("could not allocate a unique asset paste path")
        reserved.add(candidate_key)
        reserved.add(base_key)
        result.append((source, resolved_path(candidate)))
    return result


def _iter_asset_move_pairs(old_path: str, new_path: str):
    if os.path.isdir(old_path):
        for dirpath, _dirnames, filenames in os.walk(old_path):
            rel_dir = relative_path(dirpath, old_path, allow_root=True)
            mapped_dir = new_path if rel_dir == "." else os.path.join(new_path, rel_dir)
            for filename in filenames:
                if filename.lower().endswith(".meta"):
                    continue
                yield os.path.join(dirpath, filename), os.path.join(mapped_dir, filename)
    elif os.path.isfile(old_path):
        if old_path.lower().endswith(".meta"):
            return
        yield old_path, new_path


def on_asset_mutation(change) -> None:
    """Project UI consequences registered with the global mutation service."""
    from infernux.engine.interaction import AssetMutationKind, iter_asset_mutations

    from . import asset_details_renderer

    for mutation in iter_asset_mutations(change):
        old_path = mutation.source_path
        new_path = mutation.destination_path
        asset_details_renderer.invalidate_asset(old_path, keep_view=mutation.kind is AssetMutationKind.MODIFIED)
        if new_path:
            asset_details_renderer.invalidate_asset(new_path)


def _notify_asset_moved(
    old_path: str,
    new_path: str,
    asset_database=None,
    *,
    origin="system",
    operation_id: str = "",
    publish_interaction: bool = True,
    write_scope=None,
):
    from infernux.core.assets import AssetManager

    result = AssetManager._move_project_asset(
        old_path,
        new_path,
        database=asset_database,
        origin=origin,
        operation_id=operation_id,
        publish_interaction=publish_interaction,
        write_scope=write_scope,
    )
    if not result:
        raise RuntimeError(f"AssetDatabase failed to move '{old_path}' to '{new_path}'")
    return result

def asset_mutation_scope(paths, *, directories=(), asset_database=None, delete=False, write_scope=None):
    """Claim paths before reading rename patches, Undo snapshots or changing disk.

    Directory ranges include future children. Native catalog facts supply the
    exact derived outputs a delete touches; no Library-wide lock is needed.
    """
    from infernux.core.document_store import PathWriteScope

    paths = tuple(str(path) for path in paths)
    if delete:
        from infernux.core.assets import AssetManager

        database = asset_database if asset_database is not None else AssetManager._asset_database
        targets = (database.get_deletion_write_paths(paths) if database is not None else
                   [target for path in paths for target in (path, path + ".meta")])
    else:
        targets = [target for path in paths for target in (path, path + ".meta")]
    return PathWriteScope.begin_mutation(targets, list(directories), write_scope or PathWriteScope())


def move_paths_batch(
    moves,
    asset_database=None,
    *,
    origin="system",
    operation_id: str = "",
    source_text_patches: dict[str, tuple[str, str]] | None = None,
    write_scope=None,
):
    """Move multiple workspace roots through one editor/catalog transaction."""
    roots: list[tuple[str, str]] = []
    source_keys: set[str] = set()
    destination_keys: set[str] = set()
    for old_path, new_path in moves or ():
        if not old_path or not new_path or not os.path.exists(old_path):
            return None
        old_abs = resolved_path(old_path)
        new_abs = resolve_destination_path(new_path)
        case_only = is_case_only_rename(old_abs, new_abs)
        if same_path(old_abs, new_abs) and not case_only:
            continue
        old_key = path_key(old_abs)
        new_key = path_key(new_abs)
        if old_key in source_keys or new_key in destination_keys:
            raise ValueError("asset move batch contains duplicate sources or destinations")
        if os.path.exists(new_abs) and not (case_only and same_path(old_abs, new_abs)):
            return None
        if os.path.isdir(old_abs) and is_path_within(new_abs, old_abs, allow_root=False):
            return None
        if any(
            is_path_within(old_abs, existing, allow_root=True)
            or is_path_within(existing, old_abs, allow_root=True)
            for existing, _destination in roots
        ):
            raise ValueError("asset move batch contains overlapping workspace roots")
        source_keys.add(old_key)
        destination_keys.add(new_key)
        roots.append((old_abs, new_abs))

    if not roots:
        return tuple()

    paths = [path for pair in roots for path in pair]
    # Workspace roots cover their potential children, including a destination
    # which does not exist yet; adjacent sidecars are separate exact paths.
    directories = paths
    with asset_mutation_scope(paths, directories=directories, write_scope=write_scope) as write_scope:
        for source, destination in roots:
            case_only = is_case_only_rename(source, destination)
            if not os.path.exists(source) or (
                os.path.exists(destination) and not (case_only and same_path(source, destination))
            ):
                return None
        move_pairs = [
            pair
            for old_root, new_root in roots
            for pair in _iter_asset_move_pairs(old_root, new_root)
        ]
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import AssetMutationService

        mutations = AssetMutationService.instance()
        database = AssetManager._mutation_database(asset_database)
        asset_relocation_entries = tuple(
            (
                old_file,
                new_file,
                database.get_guid_from_path(old_file) if database is not None else "",
            )
            for old_file, new_file in move_pairs
        )
        relocation_entries = asset_relocation_entries + tuple(
            (old_root, new_root, "")
            for old_root, new_root in roots
            if os.path.isdir(old_root)
        )
        plan = None
        if mutations is not None and relocation_entries:
            plan = mutations.prepare_relocation(
                relocation_entries,
                origin=origin,
                operation_id=operation_id,
            )
        workspace_moves: list[tuple[str, str]] = []
        patched_sources: list[tuple[str, tuple[str, str]]] = []
        database_moves: list[tuple[str, str]] = []
        try:
            if source_text_patches:
                patches_by_key = {
                    path_key(path): patch for path, patch in source_text_patches.items()
                }
                for old_abs, _new_abs in roots:
                    patch = patches_by_key.get(path_key(old_abs))
                    if patch is None:
                        continue
                    _write_source_patch(old_abs, patch[0], patch[1], write_scope=write_scope)
                    patched_sources.append((old_abs, patch))

            for old_abs, new_abs in roots:
                os.makedirs(os.path.dirname(new_abs), exist_ok=True)
                if is_case_only_rename(old_abs, new_abs):
                    os.rename(old_abs, new_abs)
                else:
                    shutil.move(old_abs, new_abs)
                workspace_moves.append((old_abs, new_abs))

            use_native_batch = (
                plan is not None
                and bool(move_pairs)
                and hasattr(database, "move_assets_batch")
                and all(guid for _source, _destination, guid in asset_relocation_entries)
            )
            if use_native_batch:
                results = AssetManager._move_project_assets(move_pairs, database=database, write_scope=write_scope)
                if len(results) != len(move_pairs) or any(not result for result in results):
                    message = next(
                        (str(getattr(result, "error", "") or "") for result in results if not result),
                        "native asset relocation batch failed",
                    )
                    raise RuntimeError(message)
                database_moves.extend(move_pairs)
            else:
                for old_file, new_file in move_pairs:
                    if plan is None and origin == "system" and not operation_id:
                        _notify_asset_moved(old_file, new_file, database, write_scope=write_scope)
                    else:
                        _notify_asset_moved(
                            old_file,
                            new_file,
                            database,
                            origin=origin,
                            operation_id=(plan.operation_id if plan is not None else operation_id),
                            publish_interaction=plan is None,
                            write_scope=write_scope,
                        )
                    database_moves.append((old_file, new_file))
            if plan is not None:
                mutations.commit_relocation(plan)
        except (OSError, RuntimeError, ValueError) as exc:
            rollback_failures = []
            for old_abs, new_abs in reversed(workspace_moves):
                try:
                    if is_case_only_rename(new_abs, old_abs):
                        os.rename(new_abs, old_abs)
                    else:
                        shutil.move(new_abs, old_abs)
                except OSError as rollback_exc:
                    rollback_failures.append(
                        RuntimeError(
                            f"asset workspace rollback failed for '{new_abs}' -> "
                            f"'{old_abs}': {rollback_exc}"
                        )
                    )
            for old_abs, patch in reversed(patched_sources):
                if not os.path.isfile(old_abs):
                    continue
                try:
                    _write_source_patch(old_abs, patch[1], patch[0], write_scope=write_scope)
                except (OSError, RuntimeError) as rollback_exc:
                    rollback_failures.append(
                        RuntimeError(
                            f"asset content rollback failed for '{old_abs}': {rollback_exc}"
                        )
                    )
            for old_file, new_file in reversed(database_moves):
                try:
                    _notify_asset_moved(
                        new_file,
                        old_file,
                        database,
                        origin="system",
                        operation_id=(plan.operation_id if plan is not None else operation_id),
                        publish_interaction=False,
                        write_scope=write_scope,
                    )
                except Exception as rollback_exc:
                    rollback_failures.append(
                        RuntimeError(
                            f"asset catalog rollback failed for '{new_file}' -> "
                            f"'{old_file}': {rollback_exc}"
                        )
                    )
            if plan is not None:
                mutations.abort_relocation(plan)
            if rollback_failures:
                raise ExceptionGroup(
                    "asset relocation failed and rollback was incomplete",
                    [exc, *rollback_failures],
                )
            raise

        return tuple(destination for _source, destination in roots)


def move_path(
    old_path: str,
    new_path: str,
    asset_database=None,
    *,
    origin="system",
    operation_id: str = "",
    source_text_patch: tuple[str, str] | None = None,
    write_scope=None,
):
    """Move or rename one workspace root through the global transaction."""
    result = move_paths_batch(
        ((old_path, new_path),),
        asset_database,
        origin=origin,
        operation_id=operation_id,
        source_text_patches=(
            {old_path: source_text_patch} if source_text_patch is not None else None
        ),
        write_scope=write_scope,
    )
    if result is None:
        return None
    if not result:
        return resolved_path(new_path) if same_path(old_path, new_path) else None
    return result[0]


def move_item_to_directory(item_path: str, dest_dir: str, asset_database=None):
    """Move *item_path* into *dest_dir*, generating a unique name on conflicts."""
    if not item_path or not dest_dir or not os.path.exists(item_path) or not os.path.isdir(dest_dir):
        return None

    item_abs = resolved_path(item_path)
    dest_abs = resolved_path(dest_dir)

    name = os.path.basename(item_abs)
    new_path = os.path.join(dest_abs, name)
    if os.path.exists(new_path) and not same_path(new_path, item_abs):
        base, ext = _split_asset_filename(name)
        if os.path.isdir(item_abs):
            base = name
            ext = ""
        unique_name = get_unique_name(dest_abs, base, ext)
        new_path = os.path.join(dest_abs, unique_name + ext)

    return move_path(item_abs, new_path, asset_database)


def _copy_file_as_new_asset(source: str, destination: str, *, write_scope=None) -> None:
    """Copy one source file while regenerating asset-owned identities."""
    if source.lower().endswith(".particlegraph"):
        from dataclasses import replace
        import uuid

        from infernux.particle.asset import ParticleGraphAsset

        from infernux.core.document_store import write_document_text
        from infernux.lib import DocumentFileState

        graph = replace(
            ParticleGraphAsset.load(source),
            stable_id=uuid.uuid4().hex,
            name=os.path.splitext(os.path.basename(destination))[0],
        )
        # Source creation belongs to this copy. The normal importer publishes
        # the new GUID's AOT product after all copied sources are present.
        write_document_text(destination, graph.canonical_json() + "\n",
                            expected_file_state=DocumentFileState(), write_scope=write_scope)
        return
    created = False
    try:
        with open(source, "rb") as original, open(destination, "xb") as copied:
            created = True
            shutil.copyfileobj(original, copied)
        shutil.copystat(source, destination)
    except Exception:
        if created:
            os.remove(destination)
        raise


def copy_path_as_new_asset(source: str, destination: str, asset_database=None, *, write_scope=None):
    """Copy a file or directory as a distinct asset and import the result.

    Sidecar metadata is never copied. ParticleGraph owns an additional AOT
    identity beyond its AssetDatabase GUID, so that identity is regenerated
    while emitter, parameter, event, and node stable IDs remain intact.
    """
    if not source or not destination or not os.path.exists(source):
        return None

    source_abs = resolved_path(source)
    destination_abs = resolved_path(destination)
    if same_path(source_abs, destination_abs) or os.path.exists(destination_abs):
        return None
    if os.path.isdir(source_abs) and is_path_within(destination_abs, source_abs):
        return None

    with asset_mutation_scope((source_abs, destination_abs),
                              directories=(source_abs, destination_abs), write_scope=write_scope) as scope:
        if not os.path.exists(source_abs) or os.path.exists(destination_abs):
            return None
        return _copy_path_as_new_asset_owned(source_abs, destination_abs, asset_database, write_scope=scope)


class _AssetCopyFailure(RuntimeError):
    def __init__(self, error, *, owns_destination: bool):
        super().__init__(str(error))
        self.owns_destination = owns_destination


def _copy_path_as_new_asset_owned(source_abs, destination_abs, asset_database, *, write_scope):

    copied_files: list[str] = []
    created_root = False
    try:
        if os.path.isdir(source_abs):
            os.mkdir(destination_abs)
            created_root = True
            for directory, dirnames, filenames in os.walk(source_abs):
                dirnames[:] = [
                    name for name in dirnames if not name.lower().endswith(".meta")
                ]
                relative = relative_path(directory, source_abs, allow_root=True)
                target_directory = (
                    destination_abs
                    if relative == "."
                    else os.path.join(destination_abs, relative)
                )
                os.makedirs(target_directory, exist_ok=True)
                for filename in filenames:
                    if filename.lower().endswith(".meta"):
                        continue
                    target = os.path.join(target_directory, filename)
                    _copy_file_as_new_asset(os.path.join(directory, filename), target, write_scope=write_scope)
                    copied_files.append(target)
        else:
            if source_abs.lower().endswith(".meta"):
                return None
            os.makedirs(os.path.dirname(destination_abs), exist_ok=True)
            _copy_file_as_new_asset(source_abs, destination_abs, write_scope=write_scope)
            created_root = True
            copied_files.append(destination_abs)
    except Exception as error:
        if created_root and os.path.isdir(destination_abs):
            shutil.rmtree(destination_abs, ignore_errors=True)
        elif created_root and os.path.exists(destination_abs):
            try:
                os.remove(destination_abs)
            except OSError:
                pass
        raise _AssetCopyFailure(error, owns_destination=created_root and os.path.exists(destination_abs)) from error

    try:
        if asset_database:
            for copied_file in copied_files:
                _import_new_asset(copied_file, asset_database, write_scope=write_scope)
    except Exception as error:
        raise _AssetCopyFailure(error, owns_destination=True) from error
    return destination_abs


# ---------------------------------------------------------------------------
# Create operations
# ---------------------------------------------------------------------------

def _write_new_text_asset(path: str, content: str) -> tuple[bool, str]:
    try:
        from infernux.core.document_store import write_document_text
        from infernux.lib import DocumentFileState

        # A checkout or another editor operation may create the file after the
        # UI's existence check. Publish only while the target is still absent.
        write_document_text(path, content, expected_file_state=DocumentFileState())
        return True, ""
    except (OSError, RuntimeError) as exc:
        return False, str(exc)


def _import_new_asset(path: str, asset_database, *, write_scope=None) -> str:
    from infernux.core.assets import AssetManager

    result = AssetManager._import_project_asset(path, asset_database, write_scope=write_scope)
    if not result or not result.guid:
        raise RuntimeError(result.error or f"AssetDatabase failed to import '{path}'")
    if path.lower().endswith(".prefab"):
        from infernux.engine.prefab_manager import _published_prefab_sources_for
        from infernux.engine.scene_manager import SceneFileManager

        if _published_prefab_sources_for(asset_database) is not None:
            SceneFileManager.instance().sync_prefab_dependents(result.guid)
    return result.guid

def create_folder(current_path: str, folder_name: str):
    """Create a folder and return ``(True, "")`` or ``(False, error_msg)``."""
    if not folder_name or not current_path:
        return AssetCreationResult(False, "Invalid folder name")

    folder_name = folder_name.strip()
    if error := _asset_name_error(folder_name):
        return AssetCreationResult(False, error)
    if not folder_name:
        return AssetCreationResult(False, "Folder name cannot be empty")
    if folder_name.lower().endswith(".meta"):
        return AssetCreationResult(False, "Folder names cannot use the reserved .meta suffix")

    new_path = os.path.join(current_path, folder_name)
    if os.path.exists(new_path):
        return AssetCreationResult(False, f"'{folder_name}' already exists")

    try:
        os.mkdir(new_path)
    except OSError as exc:
        return AssetCreationResult(False, str(exc))
    return AssetCreationResult(True, "", new_path)


def create_script(current_path: str, script_name: str, asset_database=None):
    """Create a Python script from template. Returns ``(True, "")`` or ``(False, error_msg)``."""
    if not script_name or not current_path:
        return AssetCreationResult(False, "Invalid script name")

    script_name = script_name.strip()
    if not script_name:
        return AssetCreationResult(False, "Script name cannot be empty")

    class_name = script_name
    if class_name.endswith('.py'):
        class_name = class_name[:-3]

    if not class_name.isidentifier() or keyword.iskeyword(class_name) or _asset_name_error(class_name):
        return AssetCreationResult(False, "Invalid script name (must be valid Python identifier)")

    if not script_name.endswith('.py'):
        script_name = script_name + '.py'

    file_path = os.path.join(current_path, script_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{script_name}' already exists")

    content = SCRIPT_TEMPLATE.format(class_name=class_name)
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)

    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)

    return AssetCreationResult(True, "", file_path)


def create_shader(current_path: str, shader_name: str, shader_type: str,
                   asset_database=None):
    """Create a shader file from template. Returns ``(True, "")`` or ``(False, error_msg)``."""
    if not shader_name or not current_path:
        return AssetCreationResult(False, "Invalid shader name")

    shader_name = shader_name.strip()
    if error := _asset_name_error(shader_name):
        return AssetCreationResult(False, error)
    if not shader_name:
        return AssetCreationResult(False, "Shader name cannot be empty")

    shader_type = str(shader_type).strip().lower()
    if shader_type not in _SHADER_TEMPLATES:
        return AssetCreationResult(False, "Shader type must be vert, frag, shaderlib or shadingmodel.")

    extension = f'.{shader_type}.py'
    if shader_name.lower().endswith(extension):
        shader_name = shader_name[:-len(extension)]

    words = re.split(r'[\s_\-]+', shader_name)
    shader_id = ''.join(word[:1].upper() + word[1:] for word in words if word)
    if not shader_id.isidentifier() or keyword.iskeyword(shader_id):
        return AssetCreationResult(False, "Shader name must form a Python class identifier")
    stem = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', shader_name)
    stem = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', stem)
    file_name = re.sub(r'[\s_\-]+', '_', stem).lower() + f'.{shader_type}.py'
    file_path = os.path.join(current_path, file_name)

    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")

    template = _SHADER_TEMPLATES[shader_type]
    content = template.format(shader_id=shader_id, file_stem=file_name[:-len(f'.{shader_type}.py')])

    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)

    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)

    return AssetCreationResult(True, "", file_path)


def create_scene(current_path: str, scene_name: str, asset_database=None):
    """Create a ``.scene`` file from template. Returns ``(True, path)`` or ``(False, error_msg)``."""
    if not scene_name or not current_path:
        return AssetCreationResult(False, "Invalid scene name")

    scene_name = scene_name.strip()
    if error := _asset_name_error(scene_name):
        return AssetCreationResult(False, error)
    if not scene_name:
        return AssetCreationResult(False, "Scene name cannot be empty")

    if scene_name.endswith('.scene'):
        scene_name = scene_name[:-6]

    file_name = scene_name + '.scene'
    file_path = os.path.join(current_path, file_name)

    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")

    content = _document_text({
        "name": scene_name, "isPlaying": False, "objects": [],
        "identity_format": "guid-v1",
    })
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)

    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)

    return AssetCreationResult(True, file_path, file_path)


def create_material(current_path: str, material_name: str, asset_database=None):
    """Create a ``.mat`` file from template. Returns ``(True, "")`` or ``(False, error_msg)``."""
    if not material_name or not current_path:
        return AssetCreationResult(False, "Invalid material name")

    material_name = material_name.strip()
    if error := _asset_name_error(material_name):
        return AssetCreationResult(False, error)
    if not material_name:
        return AssetCreationResult(False, "Material name cannot be empty")

    if material_name.endswith('.mat'):
        material_name = material_name[:-4]

    file_name = material_name + '.mat'
    file_path = os.path.join(current_path, file_name)

    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")

    content = _document_text(_new_material_document(material_name))
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)

    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)

    # Publish the exact document already in memory. The Project panel can show
    # this preview before filesystem polling or a later material save completes.
    from infernux.core.assets import AssetManager
    AssetManager._prime_material_preview(file_path, content)

    return AssetCreationResult(True, "", file_path)


def create_physic_material(current_path: str, material_name: str, asset_database=None):
    """Create and import a strict ``.physicMaterial`` asset."""
    if not current_path or not material_name:
        return AssetCreationResult(False, "Invalid PhysicMaterial name")
    material_name = material_name.strip()
    if error := _asset_name_error(material_name):
        return AssetCreationResult(False, error)
    if not material_name:
        return AssetCreationResult(False, "PhysicMaterial name cannot be empty")
    extension = ".physicMaterial"
    if material_name.lower().endswith(extension.lower()):
        material_name = material_name[:-len(extension)]
    file_name = material_name + extension
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")

    from infernux.core.physic_material import PhysicMaterial

    written, error = _write_new_text_asset(file_path, _document_text(PhysicMaterial().serialize_document()))
    if not written:
        return AssetCreationResult(False, error)
    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except (OSError, RuntimeError, ValueError) as exc:
            return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_render_texture(current_path: str, asset_name: str, asset_database=None):
    """Create an imported target description without allocating a GPU target."""
    from infernux.lib import _Infernux

    if not current_path or not asset_name.strip():
        return AssetCreationResult(False, "RenderTexture name cannot be empty")
    extension = ".rendertexture"
    name = asset_name.strip()
    if error := _asset_name_error(name):
        return AssetCreationResult(False, error)
    if name.casefold().endswith(extension):
        name = name[:-len(extension)]
    if not name:
        return AssetCreationResult(False, "RenderTexture name cannot be empty")
    path = os.path.join(current_path, name + extension)
    if os.path.exists(path):
        return AssetCreationResult(False, f"'{name + extension}' already exists")
    description = _Infernux._RenderTextureDesc()
    # Project assets are ready for Camera assignment; compute-only targets may
    # explicitly disable depth in the Inspector. Low-level defaults stay color-only.
    description.depth_format = _Infernux.PixelFormat.D32_SFLOAT
    content = _document_text(json.loads(_Infernux._render_texture_description_to_json(description)))
    written, error = _write_new_text_asset(path, content)
    if not written:
        return AssetCreationResult(False, error)
    if asset_database is not None:
        try:
            _import_new_asset(path, asset_database)
        except (OSError, RuntimeError, ValueError) as exc:
            return AssetCreationResult(False, str(exc), path)
    return AssetCreationResult(True, "", path)


def create_data_asset(current_path: str, asset_name: str, type_id: str, asset_database=None, *, value=None):
    """Create one typed ``.inxdata`` asset from its published DataAsset class."""
    if not current_path or not asset_name:
        return AssetCreationResult(False, "Invalid DataAsset name")
    asset_name = asset_name.strip()
    if error := _asset_name_error(asset_name):
        return AssetCreationResult(False, error)
    if not asset_name:
        return AssetCreationResult(False, "DataAsset name cannot be empty")
    if asset_name.lower().endswith(".inxdata"):
        asset_name = asset_name[:-len(".inxdata")]
    if not asset_name or os.path.basename(asset_name) != asset_name:
        return AssetCreationResult(False, "Invalid DataAsset name")

    from infernux.components.serializable_object import get_serializable_class, get_serializable_type_id
    from infernux.core.data_asset import DataAsset

    asset_type = get_serializable_class(str(type_id or "").strip())
    if asset_type is None or asset_type is DataAsset or not issubclass(asset_type, DataAsset):
        return AssetCreationResult(False, f"Unknown DataAsset type: {type_id}")
    if value is not None and (
        not isinstance(value, DataAsset)
        or get_serializable_type_id(value) != get_serializable_type_id(asset_type)
    ):
        return AssetCreationResult(False, "Initial value must have the requested DataAsset type")

    file_name = asset_name + ".inxdata"
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")
    try:
        # Preloads can retain a value from before a script type publication.
        # Materialize its document with the current authoritative schema.
        initial = asset_type() if value is None else asset_type.from_document(value.serialize_document())
        initial._require_authoring_write()
        file_path, asset_database = initial._resolve_project_path(file_path, asset_database)
        content = _document_text(initial.serialize_document())
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return AssetCreationResult(False, str(exc))
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)
    try:
        from infernux.core.assets import AssetManager
        guid = _import_new_asset(file_path, asset_database)
        initial._bind_asset(file_path, guid)
        AssetManager.invalidate(guid)
        AssetManager._put_cache(guid, initial)
    except Exception as exc:
        return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_prefab_from_gameobject(game_object, current_path: str,
                                  asset_database=None,
                                  source_canvas_name: str = ""):
    """Save a GameObject hierarchy as a ``.prefab`` file.

    Returns ``(True, file_path)`` or ``(False, error_msg)``.
    """
    if game_object is None or not current_path:
        return AssetCreationResult(False, "Invalid parameters")

    from infernux.engine.prefab_manager import (
        PREFAB_EXTENSION,
        _link_created_prefab_source,
        _invalidate_prefab_template_cache,
        serialize_prefab_document,
    )

    prefab_name = get_unique_name(current_path, game_object.name, PREFAB_EXTENSION)
    if error := _asset_name_error(prefab_name):
        return AssetCreationResult(False, error)
    file_path = os.path.join(current_path, prefab_name + PREFAB_EXTENSION)

    try:
        document = serialize_prefab_document(game_object, source_canvas_name=source_canvas_name)
        content = json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    except Exception as exc:
        return AssetCreationResult(False, str(exc))
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)
    try:
        guid = _import_new_asset(file_path, asset_database) if asset_database else ""
        _invalidate_prefab_template_cache(file_path, guid)
        if not _link_created_prefab_source(game_object, file_path, asset_database):
            return AssetCreationResult(False, "Prefab asset was saved, but its source hierarchy could not be linked", file_path)
        return AssetCreationResult(True, file_path, file_path)
    except Exception as exc:
        return AssetCreationResult(False, str(exc), file_path)


def _create_document_asset(current_path, asset_name, extension, label, document_factory, asset_database):
    """One portable name/write/import path for ordinary serialized asset templates."""
    if not asset_name or not current_path:
        return AssetCreationResult(False, f"Invalid {label.lower()} name")
    name = asset_name.strip()
    if error := _asset_name_error(name):
        return AssetCreationResult(False, error)
    if name.endswith(extension):
        name = name[:-len(extension)]
    file_name = name + extension
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")
    written, error = _write_new_text_asset(file_path, _document_text(document_factory(name)))
    if not written:
        return AssetCreationResult(False, error)
    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_animclip(current_path: str, clip_name: str, asset_database=None):
    """Create and import one strict ``.animclip2d`` asset."""
    from infernux.core.animation_clip import AnimationClip

    return _create_document_asset(current_path, clip_name, '.animclip2d', 'Animation clip',
                                  lambda name: AnimationClip(name=name).to_dict(), asset_database)


def create_animclip3d(current_path: str, clip_name: str, asset_database=None):
    """Create and import one strict ``.animclip3d`` asset."""
    from infernux.core.animation_clip3d import AnimationClip3D

    return _create_document_asset(current_path, clip_name, '.animclip3d', '3D animation clip',
                                  lambda name: AnimationClip3D(name=name).to_dict(), asset_database)


def create_animfsm(current_path: str, fsm_name: str, asset_database=None):
    """Create and import one strict ``.animfsm`` asset."""
    from infernux.core.anim_state_machine import AnimStateMachine

    return _create_document_asset(current_path, fsm_name, '.animfsm', 'State machine',
                                  lambda name: AnimStateMachine(name=name).to_dict(), asset_database)


def create_particlegraph(current_path: str, graph_name: str, asset_database=None):
    """Create and AOT-compile a strict ``.particlegraph`` authoring asset."""
    if not graph_name or not current_path:
        return AssetCreationResult(False, "Invalid Particle Graph name")

    graph_name = graph_name.strip()
    if error := _asset_name_error(graph_name):
        return AssetCreationResult(False, error)
    if not graph_name:
        return AssetCreationResult(False, "Particle Graph name cannot be empty")
    if graph_name.lower().endswith(".particlegraph"):
        graph_name = graph_name[: -len(".particlegraph")]

    file_name = graph_name + ".particlegraph"
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")

    from infernux.particle.asset import ParticleGraphAsset

    try:
        from infernux.lib import DocumentFileState
        ParticleGraphAsset(name=graph_name).save(file_path, expected_file_state=DocumentFileState())
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return AssetCreationResult(False, str(exc))

    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_render_effect(
    current_path: str,
    effect_name: str,
    feature_type: str,
    asset_database=None,
):
    """Create and import one strict reusable ``.effect`` source asset."""
    if not current_path or not effect_name:
        return AssetCreationResult(False, "Invalid Render Effect name")
    effect_name = effect_name.strip()
    if error := _asset_name_error(effect_name):
        return AssetCreationResult(False, error)
    if not effect_name:
        return AssetCreationResult(False, "Render Effect name cannot be empty")
    if effect_name.lower().endswith(".effect"):
        effect_name = effect_name[:-len(".effect")]

    from infernux.renderstack.render_effect_asset import (
        RenderEffectAsset,
        dump_render_effect_document,
    )
    from infernux.renderstack.render_effect_compiler import get_render_effect_feature

    try:
        feature = get_render_effect_feature(feature_type)
        content = dump_render_effect_document(
            feature.with_parameter_defaults(RenderEffectAsset(feature_type=feature_type))
        )
    except (TypeError, ValueError) as exc:
        return AssetCreationResult(False, str(exc))

    file_name = effect_name + ".effect"
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)
    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_render_effect_group(current_path: str, group_name: str, asset_database=None):
    """Create and import one empty strict ``.effectgroup`` source asset."""
    if not current_path or not group_name:
        return AssetCreationResult(False, "Invalid Render Effect Group name")
    group_name = group_name.strip()
    if error := _asset_name_error(group_name):
        return AssetCreationResult(False, error)
    if not group_name:
        return AssetCreationResult(False, "Render Effect Group name cannot be empty")
    if group_name.lower().endswith(".effectgroup"):
        group_name = group_name[:-len(".effectgroup")]

    from infernux.renderstack.render_effect_asset import (
        RenderEffectGroupAsset,
        dump_render_effect_document,
    )

    file_name = group_name + ".effectgroup"
    file_path = os.path.join(current_path, file_name)
    if os.path.exists(file_path):
        return AssetCreationResult(False, f"'{file_name}' already exists")
    content = dump_render_effect_document(RenderEffectGroupAsset())
    written, error = _write_new_text_asset(file_path, content)
    if not written:
        return AssetCreationResult(False, error)
    if asset_database:
        try:
            _import_new_asset(file_path, asset_database)
        except Exception as exc:
            return AssetCreationResult(False, str(exc), file_path)
    return AssetCreationResult(True, "", file_path)


def create_animtimeline(current_path: str, timeline_name: str, asset_database=None):
    """Create and import one strict ``.animtimeline`` asset."""
    from infernux.core.animation_timeline import AnimationTimeline

    return _create_document_asset(current_path, timeline_name, '.animtimeline', 'Timeline',
                                  lambda name: AnimationTimeline(name=name).to_dict(), asset_database)


def create_timelinefsm(current_path: str, fsm_name: str, asset_database=None):
    """Create and import one strict ``.timelinefsm`` asset."""
    from infernux.core.anim_state_machine import AnimStateMachine

    return _create_document_asset(current_path, fsm_name, '.timelinefsm', 'Timeline FSM',
                                  lambda name: AnimStateMachine(name=name, mode='timeline').to_dict(), asset_database)


# ---------------------------------------------------------------------------
# Delete & Rename
# ---------------------------------------------------------------------------

def _quarantine_root_for_delete(item_path: str, asset_database=None) -> str:
    """Return a same-volume hidden quarantine directory inside the project."""
    project_root = ""
    if asset_database is not None:
        project_root = str(getattr(asset_database, "project_root", "") or "").strip()
    if not project_root:
        try:
            from infernux.engine.project_context import get_project_root

            project_root = str(get_project_root() or "").strip()
        except Exception:
            project_root = ""
    base_dir = (
        os.path.join(project_root, "Library", ".inx-trash")
        if project_root and os.path.isdir(project_root)
        else os.path.join(os.path.dirname(os.path.abspath(item_path)), ".inx-trash")
    )
    os.makedirs(base_dir, exist_ok=True)
    import uuid

    tx_dir = os.path.join(base_dir, uuid.uuid4().hex)
    os.makedirs(tx_dir, exist_ok=True)
    return tx_dir


def _move_with_transient_retry(src: str, dst: str, attempts: int = 5) -> None:
    import gc

    last_exc = None
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            gc.collect()
            time.sleep(0.08 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def delete_item(item_path: str, asset_database=None, *, write_scope=None):
    """Move the asset to quarantine before retiring its database entry.

    If the move fails, leave the asset, its metadata, and its GUID registered.
    """
    if not item_path or not os.path.exists(item_path):
        return False

    with asset_mutation_scope((item_path,), directories=(item_path,),
                              asset_database=asset_database, delete=True, write_scope=write_scope) as write_scope:
        is_dir = os.path.isdir(item_path)
        from infernux.core.assets import AssetManager
        database = asset_database if asset_database is not None else AssetManager._asset_database

        deleted_children = []
        if is_dir:
            if database is None:
                database = AssetManager.require_asset_database()
            # Capture child identities before moving the source files.
            for directory, subdirectories, filenames in os.walk(item_path):
                subdirectories.sort()
                for filename in sorted(filenames):
                    if filename.lower().endswith('.meta'):
                        continue
                    path = os.path.join(directory, filename)
                    guid = database.get_guid_from_path(path)
                    if guid:
                        deleted_children.append((path, guid))

        deleted_script_guid = ""
        if not is_dir and item_path.lower().endswith('.py'):
            if database is not None:
                deleted_script_guid = str(database.get_guid_from_path(item_path) or "").strip()
            if not deleted_script_guid:
                from infernux.core.asset_types import read_meta_guid
                deleted_script_guid = read_meta_guid(item_path)

        # Phase 1: Atomically quarantine target (and its root .meta sidecar) into
        # same-volume `.inx-trash/<tx>`. If ANY file inside `item_path` is held
        # open exclusively by another process, Windows blocks the rename here
        # before changing any metadata or GUID mappings.
        trash_dir = ""
        moved_pairs: list[tuple[str, str]] = []
        meta_path = item_path + ".meta"
        try:
            trash_dir = _quarantine_root_for_delete(item_path, database)
            quarantined_target = os.path.join(trash_dir, "target")
            _move_with_transient_retry(item_path, quarantined_target)
            moved_pairs.append((quarantined_target, item_path))
            if os.path.exists(meta_path):
                quarantined_meta = os.path.join(trash_dir, "target.meta")
                _move_with_transient_retry(meta_path, quarantined_meta)
                moved_pairs.append((quarantined_meta, meta_path))
        except OSError as exc:
            # Roll back a partial quarantine move before changing the asset registration.
            for q_src, orig_dst in reversed(moved_pairs):
                try:
                    if os.path.exists(q_src) and not os.path.exists(orig_dst):
                        os.replace(q_src, orig_dst)
                except OSError:
                    pass
            if trash_dir:
                shutil.rmtree(trash_dir, ignore_errors=True)
            Debug.log_warning(
                f"Cannot delete '{os.path.basename(item_path)}': "
                f"file may be in use by another process. ({type(exc).__name__}: {exc})"
            )
            return False

        # Phase 2: Source & sidecar are safely off the live path; commit catalog retirement.
        if is_dir or item_path.lower().endswith('.py'):
            from infernux.components.script_loader import clear_deleted_script_errors
            clear_deleted_script_errors(item_path)

        try:
            if not is_dir:
                if not AssetManager.delete_asset(
                    item_path,
                    database=asset_database,
                    guid_hint=deleted_script_guid,
                    write_scope=write_scope,
                ):
                    raise RuntimeError(f"AssetDatabase failed to delete '{item_path}'")
            else:
                for path, guid in deleted_children:
                    if not AssetManager.delete_asset(path, database=database, guid_hint=guid, write_scope=write_scope):
                        raise RuntimeError(f"AssetDatabase failed to delete '{path}'")
        except Exception:
            # Restore quarantined files if catalog commit unexpectedly rejected deletion.
            for q_src, orig_dst in reversed(moved_pairs):
                try:
                    if os.path.exists(q_src) and not os.path.exists(orig_dst):
                        os.replace(q_src, orig_dst)
                except OSError:
                    pass
            if trash_dir:
                shutil.rmtree(trash_dir, ignore_errors=True)
            raise

        # Phase 3: Purge quarantined payload on disk.
        if trash_dir:
            shutil.rmtree(trash_dir, ignore_errors=True)

        if is_dir:
            from infernux.engine.interaction import AssetMutationKind, AssetMutationService

            mutations = AssetMutationService.instance()
            if mutations is not None:
                mutations.publish_content_change(item_path, AssetMutationKind.DELETED)

        # Invalidate inspector cache so a recreated file won't reuse stale data
        from . import asset_details_renderer
        asset_details_renderer.invalidate_asset(item_path)
        return True


def rename_destination(old_path: str, new_name: str) -> str:
    """Return the canonical destination used by an editor rename intent."""
    if not old_path or not new_name:
        return ""
    safe_name = new_name.strip()
    if _asset_name_error(safe_name):
        return ""
    if os.path.isfile(old_path):
        _base, extension = _split_asset_filename(os.path.basename(old_path))
        if extension and not safe_name.casefold().endswith(extension.casefold()):
            safe_name += extension
    return os.path.join(os.path.dirname(old_path), safe_name)


def do_rename(
    old_path: str,
    new_name: str,
    asset_database=None,
    *,
    origin="system",
    operation_id: str = "",
    write_scope=None,
):
    """Rename a file or directory. Returns the new path on success, ``None`` on failure."""
    new_path = rename_destination(old_path, new_name)
    if not new_path:
        return None
    if old_path == new_path:
        return new_path  # Nothing to do

    directories = (old_path, new_path)
    with asset_mutation_scope((old_path, new_path), directories=directories, write_scope=write_scope) as write_scope:
        source_text_patch = _build_rename_content_patch(old_path, new_path)

        return move_path(
            old_path,
            new_path,
            asset_database,
            origin=origin,
            operation_id=operation_id,
            source_text_patch=source_text_patch,
            write_scope=write_scope,
        )


def _build_rename_content_patch(old_path: str, new_path: str) -> tuple[str, str] | None:
    """Build a reversible patch through the shared asset-content registry."""
    from infernux.engine.interaction import AssetRenameContentRegistry

    return AssetRenameContentRegistry.instance().build_patch(old_path, new_path)
