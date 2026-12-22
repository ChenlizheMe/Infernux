"""Revision-checked hints from completed scene graphs, never graph selection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from infernux.engine.filesystem import write_json_atomic


class SceneShaderPreloadHints:
    def __init__(self, root, native, database):
        from infernux.lib import AssetDependencyGraph, AssetRegistry, _Infernux

        self.root = Path(root)
        self.path = self.root / 'Library' / 'SceneShaderPreload.json'
        self.database = database
        self.registry = AssetRegistry.instance()
        self.dependencies = AssetDependencyGraph.instance().get_dependencies
        host = native._acquire_compute_host()
        self.device = dict(host.device_capabilities)
        self.contract = _Infernux._shader_author_contract()
        self._tickets = []
        self._recorded = None
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            self.entries = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self.entries = {}

    def _context(self, paths):
        guids = set()
        for path in paths:
            guid = self.database.get_guid_from_catalog_path(os.path.abspath(path)) if path else ''
            if not guid:
                return ()
            guids.add(guid)
        return tuple(sorted(guids))

    @staticmethod
    def _entry_key(active, context):
        # The same active scene can select a different graph with additive scenes.
        return '/'.join((active, *(guid for guid in context if guid != active)))

    def _revisions(self, guids):
        """Use the catalog's published source revisions, without reopening assets."""
        result = {}
        for guid in guids:
            metadata = self.database.get_meta_by_guid(guid)
            if metadata is None:
                return None
            revision = metadata.get_string('content_hash')
            if not revision:
                return None
            result[guid] = [self.database.get_path_from_guid(guid), revision]
        return result

    @staticmethod
    def _engine_revisions(paths):
        # Only actual pipeline classes outside the asset catalog need a file
        # stamp; their installed engine source has no project asset GUID.
        try:
            result = {}
            for path in paths:
                stat = os.stat(path)
                result[path] = [stat.st_mtime_ns, stat.st_size]
            return result
        except OSError:
            return None

    def record(self, active_path, resident_paths, shader_guids, revision, pipeline_sources=()):
        """Only called with the completed sample for this exact active Scene."""
        active = self.database.get_guid_from_catalog_path(os.path.abspath(active_path))
        context = self._context(resident_paths)
        shaders = tuple(sorted(set(shader_guids)))
        token = active, context, shaders, revision, self.database.catalog_generation
        if not active or not context or not shaders or token == self._recorded:
            return
        self._recorded = token
        if callable(pipeline_sources):
            pipeline_sources = pipeline_sources()
        source_guids, engine_sources = [], []
        for source in pipeline_sources:
            guid = self.database.get_guid_from_catalog_path(str(source))
            if guid:
                source_guids.append(guid)
            else:
                engine_sources.append(os.path.abspath(source))
        roots = tuple(sorted(set((*shaders, *source_guids))))
        # Shader author dependencies already enumerate the source inputs read
        # by that compiled program. Do not traverse the Scene's asset tree.
        dependencies = {guid: sorted(self.dependencies(guid)) for guid in roots}
        inputs = sorted(set((*context, *roots, *(value for values in dependencies.values() for value in values))))
        revisions = self._revisions(inputs)
        engine = self._engine_revisions(engine_sources)
        if revisions is None or engine is None:
            return
        entry = dict(context=list(context), shaders=list(shaders), revisions=revisions,
                     dependencies=dependencies, engine=engine,
                     contract=self.contract, device=self.device)
        key = self._entry_key(active, context)
        if self.entries.get(key) == entry:
            return
        self.entries[key] = entry
        if len(self.entries) > 64:
            del self.entries[next(iter(self.entries))]
        try:
            write_json_atomic(self.path, self.entries, indent=None)
        except OSError:
            pass  # Optional Library data cannot fail a completed scene publication.

    def begin(self, active_path, resident_paths):
        active = self.database.get_guid_from_catalog_path(os.path.abspath(active_path))
        context = self._context(resident_paths)
        entry = self.entries.get(self._entry_key(active, context))
        if (not isinstance(entry, dict) or entry.get('contract') != self.contract
                or entry.get('device') != self.device or entry.get('context') != list(context)):
            return False
        shaders = entry.get('shaders')
        if not isinstance(shaders, list) or not shaders or not all(isinstance(guid, str) for guid in shaders):
            return False
        revisions = entry.get('revisions')
        dependencies = entry.get('dependencies')
        engine = entry.get('engine')
        if not isinstance(revisions, dict) or not isinstance(dependencies, dict) or not isinstance(engine, dict):
            return False
        if self._revisions(revisions) != revisions or self._engine_revisions(engine) != engine:
            return False
        if any(sorted(self.dependencies(guid)) != values for guid, values in dependencies.items()):
            return False
        # AssetRegistry deduplicates both published programs and outstanding work.
        # Holding its tickets starts background preparation beside the document read.
        pending_guids = {ticket.guid for ticket in self._tickets}
        self._tickets.extend(self.registry.begin_load_shader_by_guid(guid) for guid in shaders
                             if guid not in pending_guids and not self.registry.is_loaded(guid))
        return True

    def poll(self):
        if not self._tickets:
            return
        from infernux.debug import Debug

        pending = []
        deadline = time.perf_counter() + .004
        for index, ticket in enumerate(self._tickets):
            try:
                if not self.registry.try_commit_asset_load(ticket):
                    pending.append(ticket)
            except (RuntimeError, ValueError) as error:
                # The real graph still acquires its exact current source and owns
                # diagnostics if the hinted program is actually required.
                Debug.log_warning(f'Scene shader preloading: {error}')
            if time.perf_counter() >= deadline:
                pending.extend(self._tickets[index + 1:])
                break
        self._tickets = pending

    def close(self):
        # Tickets can be shared by other Worlds. Do not cancel their work.
        self._tickets.clear()
