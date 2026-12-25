"""Schedule cooked scene dependencies and optional desktop Vulkan workers."""

import json
import os
from pathlib import Path
import sys
from weakref import WeakKeyDictionary

from infernux.engine.path_utils import resolved_path
from infernux.engine.player_log import write_player_log


SCENE_COMPILATION_FILENAME = "SceneCompilation.json"


class PlayerCompilation:
    def __init__(self, native, catalog, plans, startup_records):
        self._native = native
        self._plans = {}
        self._pipelines = []
        self._requests = WeakKeyDictionary()
        self._running = set()
        self._native_pending = set()
        self._ready = set()
        self.physics_ready = False
        self._warmups = {}
        cores = os.cpu_count() or 2
        self._background_workers = min(2, max(1, cores // 8))
        self._urgent_workers = min(4, max(2, cores // 4))
        self._threads_per_worker = 2 if cores >= 8 else 1
        self._workers = {}
        self._merges = {}
        self._merged = set()
        self._session = None
        self._executor = None
        self._use_processes = False
        self._receipt = None
        self._cached = set()
        self._seed_cache = None
        self._shader_loads = {}

        identities = {}
        self._dependencies = {}
        self._background = {}
        for plan in plans:
            path = resolved_path(catalog.resolve_scene(plan["scene"]))
            ids = []
            for recipe in plan["graphics"]:
                key = json.dumps({name: value for name, value in recipe.items() if name != "cost"},
                                 sort_keys=True, separators=(",", ":"))
                index = identities.setdefault(key, len(self._pipelines))
                if index == len(self._pipelines):
                    self._pipelines.append({**recipe, "id": index})
                ids.append(index)
            ordered = tuple(sorted(dict.fromkeys(ids), key=lambda i: -self._pipelines[i].get("cost", 0)))
            self._dependencies[path] = ordered
            # Small fullscreen passes are prepared on the renderer's device
            # only when their scene is requested. They need no worker process.
            self._background.update(dict.fromkeys(i for i in ordered if "preload_guid" not in self._pipelines[i]))
            self._plans[path] = plan
            types = set(plan["component_types"])
            self._warmups[path] = tuple(record for record in startup_records if record["type_guid"] in types)
        if self._background:
            self._configure_process_cache(key for key, i in identities.items() if i in self._background)

    def _configure_process_cache(self, identities):
        package = os.environ.get("_INFERNUX_PLAYER_DATA_ROOT")
        if not (package and sys.platform in {"win32", "linux"}):
            return
        identity = os.environ["_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256"]
        path, self._merge, self._cache_persisted = self._native._vulkan_pipeline_cache()
        if not path:
            return
        self._pipeline_cache = Path(path)
        if self._pipeline_cache.is_file():
            self._seed_cache = str(self._pipeline_cache)
        self._receipt = self._pipeline_cache.with_suffix(".scene-recipes.json")
        self._identity = [identity, self._pipeline_cache.name, list(identities)]
        if self._pipeline_cache.is_file() and self._receipt.is_file():
            try:
                receipt = json.loads(self._receipt.read_bytes())
            except (OSError, ValueError):
                receipt = None
            if receipt == self._identity:
                self._cached.update(self._background)
        if len(self._cached) == len(self._background):
            write_player_log(f"[Compilation] Vulkan cache covers {len(self._cached)} cooked pipelines")
            return
        # Web uses the same scene plans without the desktop Python worker modules.
        from concurrent.futures import ThreadPoolExecutor
        from tempfile import TemporaryDirectory

        self._session = TemporaryDirectory(prefix="pipeline-compile-", dir=self._pipeline_cache.parent)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Vulkan cache merge")
        self._use_processes = True

    def request(self, owner, path, *, urgent):
        self._requests[owner] = (path, urgent)

    def release(self, owner):
        self._requests.pop(owner, None)

    def ready(self, path):
        plan = self._plans.get(path)
        return plan is None or ((self.physics_ready or not plan["physics_gpu"])
                                and self._ready.issuperset(self._dependencies[path]))

    def warmup_records(self, path):
        return self._warmups.get(path, ())

    def _launch(self, indices):
        import subprocess

        job = Path(self._session.name, str(indices[0]))
        job.mkdir()
        request = job / "request.json"
        request.write_text(json.dumps({"graphics": [self._pipelines[index] for index in indices],
                                       "threads": self._threads_per_worker, "seed": self._seed_cache}), encoding="utf-8")
        process = subprocess.Popen(
            (sys.executable, "--infernux-compile-cache", str(request)),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._workers[process] = (indices, job)
        self._running.update(indices)
        write_player_log(f"[Compilation] worker {process.pid} started for {len(indices)} Vulkan pipelines")

    def _worker_failed(self, indices, error):
        from infernux.debug import Debug

        self._use_processes = False
        self._running.difference_update(indices)
        Debug.log_warning(f"Player Vulkan compile worker unavailable: {error}. Using the current device.")
        write_player_log(f"[Compilation] worker failed: {error}")

    def _collect_workers(self):
        for process, (indices, job) in tuple(self._workers.items()):
            code = process.poll()
            if code is None:
                continue
            del self._workers[process]
            if code:
                log = job / "crash.log"
                self._worker_failed(indices, log.read_text(encoding="utf-8") if log.is_file() else f"exit {code}")
                continue
            try:
                cache = (job / "result.txt").read_text(encoding="utf-8")
                merge = self._executor.submit(self._merge, cache)
                self._merges[merge] = indices
            except OSError as error:
                self._worker_failed(indices, error)
        for merge, indices in tuple(self._merges.items()):
            if not merge.done():
                continue
            del self._merges[merge]
            self._running.difference_update(indices)
            try:
                merge.result()
            except RuntimeError as error:
                self._worker_failed(indices, error)
            else:
                self._merged.update(indices)
                self._cached.update(indices)
                write_player_log(f"[Compilation] merged {len(indices)} Vulkan pipelines")

    def close(self):
        self._shader_loads.clear()
        for process in self._workers:
            if process.poll() is None:
                process.terminate()
        for process in self._workers:
            process.wait()
        self._workers.clear()
        if self._executor is not None:
            self._executor.shutdown()
            self._session.cleanup()
            self._executor = self._session = None

    def _shader_ready(self, guid):
        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        ticket = self._shader_loads.get(guid)
        if ticket is None:
            if registry.is_loaded(guid):
                return True
            # Share the scene transaction's ticket. AcquireProgram in the
            # native pipeline cache must never wait for a cold shader read.
            ticket = registry.begin_load_shader_by_guid(guid)
            self._shader_loads[guid] = ticket
        if not registry.try_commit_asset_load(ticket):
            return False
        del self._shader_loads[guid]
        return True

    def pump(self):
        if self._shader_loads and not self._requests:
            # A cancelled request may share a ticket with another loader.
            self._shader_loads.clear()
        if len(self._ready) == len(self._pipelines) or (
                not self._requests and not self._running and not self._background):
            if self._receipt is not None and self._merged and self._cache_persisted():
                from infernux.engine.filesystem import write_json_atomic

                self._executor.submit(write_json_atomic, self._receipt, self._identity, indent=None)
                self._receipt = None
            return
        completed = self._native._poll_startup_graphics() if self._native_pending else ()
        self._ready.update(completed)
        for index in completed:
            self._background.pop(index, None)
        self._running.difference_update(completed)
        self._native_pending.difference_update(completed)
        self._collect_workers()

        requests = tuple(self._requests.values())
        urgent = tuple(path for path, is_urgent in requests if is_urgent and not self.ready(path))
        requested = tuple(path for path, _ in requests)
        limit = self._urgent_workers if urgent else self._background_workers
        worker_slots = (limit - len(self._workers) - len(self._merges)) if self._use_processes else 0
        candidates = dict.fromkeys((*urgent, *requested))
        ordered_ids = dict.fromkeys(index for path in candidates for index in self._dependencies.get(path, ()))
        ordered_ids.update(self._background)
        outstanding = [index for index in ordered_ids
                       if index not in self._ready and index not in self._running]
        if self._use_processes:
            cold = [index for index in outstanding if index in self._background and index not in self._cached]
            for start in range(0, min(len(cold), worker_slots * self._threads_per_worker), self._threads_per_worker):
                indices = cold[start:start + self._threads_per_worker]
                try:
                    self._launch(indices)
                except OSError as error:
                    self._worker_failed(indices, error)
                    break
            outstanding = [index for index in outstanding if index not in self._background or index in self._cached]
        available = max(0, (self._urgent_workers if urgent else 2) - len(self._native_pending))
        batch = outstanding[:available]
        shaders = dict.fromkeys(self._pipelines[i].get("preload_guid") for i in batch)
        waiting = {guid for guid in shaders if guid and not self._shader_ready(guid)}
        selected = [i for i in batch if self._pipelines[i].get("preload_guid") not in waiting]
        if selected:
            self._native._prepare_startup_graphics(json.dumps([self._pipelines[index] for index in selected],
                                                           separators=(",", ":")))
            self._running.update(selected)
            self._native_pending.update(selected)


def run_compile_worker(request_path, package, resources):
    from shutil import copyfile

    from infernux.engine.platform_player_bootstrap import mount_player_content_vfs
    from infernux.lib import _Infernux

    project = Path(os.environ["_INFERNUX_PLAYER_VFS_PROJECT_ROOT"])
    mount_player_content_vfs(package, mount_point=str(project))
    request = Path(request_path)
    work = json.loads(request.read_bytes())
    if work["seed"]:
        seed = Path(work["seed"])
        copyfile(seed, request.parent / seed.name)
    cache = _Infernux._compile_vulkan_graphics_cache(
        json.dumps(work["graphics"], separators=(",", ":")), str(project), str(resources),
        str(project / "Library" / "RuntimeAssetRecords.json"), str(request.parent), work["threads"],
    )
    (request.parent / "result.txt").write_text(cache, encoding="utf-8")
