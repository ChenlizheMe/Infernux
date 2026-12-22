"""ScenePrefabMixin — extracted from SceneFileManager."""
from __future__ import annotations


import os
import copy
from typing import Optional, Callable

from infernux.debug import Debug
from infernux.engine.path_utils import resolved_path
from .scene_manager import (
    DEFAULT_SCENE_NAME,
    PREFAB_MODE_SCENE_NAME,
    _empty_scene_document,
    _get_scene_root_objects,
)


class ScenePrefabMixin:
    """ScenePrefabMixin method group for SceneFileManager."""

    def open_prefab_mode(self, prefab_path: str, preserve_undo_history: bool = False):
        """Enter Prefab Mode, pushing the current scene to memory."""
        if self.is_prefab_mode or not prefab_path or not os.path.isfile(prefab_path):
            return False

        target_path = resolved_path(prefab_path)
        database = self._asset_database
        guid = (
            str(database.get_guid_from_path(target_path) or "").strip().casefold()
            if database
            else ""
        )
        if not guid:
            Debug.log_error("Prefab Mode requires a registered Prefab asset GUID.")
            return False
        current_path = str(database.get_path_from_guid(guid) or "").strip()
        if not current_path:
            Debug.log_error("Prefab Mode asset GUID has no current file projection.")
            return False
        prefab_path = resolved_path(current_path)

        if self._is_play_mode():
            Debug.log_warning("Cannot enter Prefab Mode while in Play mode.")
            return False

        from infernux.lib import SceneManager
        from infernux.engine.component_restore import (
            instantiate_prepared_game_object_document,
            preflight_game_object_python_components,
            serialize_game_object_document_authoritatively,
        )
        from infernux.engine.prefab_manager import (
            _read_resolved_prefab_document,
            _load_prefab_template_payload,
        )
        from infernux.engine.interaction import SelectionService

        sm = SceneManager.instance()
        active_scene = sm.get_active_scene()
        if active_scene is None:
            Debug.log_warning("No active scene available for Prefab Mode.")
            return False
        if sm.get_scene(PREFAB_MODE_SCENE_NAME) is not None:
            Debug.log_error("Cannot enter Prefab Mode: its reserved scene is already resident.")
            return False

        try:
            prefab_data = _read_resolved_prefab_document(prefab_path, self._asset_database)
        except (OSError, ValueError) as exc:
            Debug.log_error(f"Failed to open prefab for Prefab Mode: {exc}")
            return False

        root_obj_data = _load_prefab_template_payload(prefab_path, "", self._asset_database)
        if root_obj_data is None:
            return False
        previous_document = active_scene.serialize_document()
        previous_document["objects"] = [
            serialize_game_object_document_authoritatively(obj)
            for obj in _get_scene_root_objects(active_scene)
        ]
        try:
            prepared_prefab = preflight_game_object_python_components(
                root_obj_data,
                asset_database=self._asset_database,
                preserve_document_ids=False,
            )
        except RuntimeError as exc:
            Debug.log_error(f"Failed to preflight prefab for Prefab Mode: {exc}")
            return False

        new_scene = None

        def publish_prefab():
            nonlocal new_scene
            new_scene = sm.create_scene(PREFAB_MODE_SCENE_NAME)
            sm.set_active_scene(new_scene)
            root_obj = instantiate_prepared_game_object_document(
                new_scene,
                root_obj_data,
                prepared_prefab,
            )
            if root_obj is None:
                raise RuntimeError("Failed to instantiate prefab in Prefab Mode.")

        try:
            self._commit_prefab_mode_transition(active_scene, publish_prefab)
        except Exception as exc:
            if new_scene is not None:
                sm.unload_scene(new_scene)
            Debug.log_error(f"Failed to publish prefab for Prefab Mode: {exc}")
            return False
        finally:
            prepared_prefab.discard()

        self._previous_scene_document = previous_document
        self._previous_scene = active_scene
        self._previous_scene_path = self._current_scene_path
        self._previous_scene_document_id = self._scene_document_id
        self.prefab_envelope = prefab_data
        self._prefab_variant_overrides = copy.deepcopy(prefab_data.get("variant", {}).get("property_overrides", []))
        self._prefab_entry_document = copy.deepcopy(prefab_data)
        self.is_prefab_mode = True
        self._prefab_mode_scene = new_scene
        self.prefab_mode_guid = guid
        self.prefab_mode_path = prefab_path
        self._current_scene_path = prefab_path
        from infernux.engine.interaction import DocumentKey, DocumentKind
        self._replace_scene_document(
            kind="prefab",
            resource_path=self.prefab_mode_path,
            title=os.path.splitext(os.path.basename(self.prefab_mode_path))[0],
            dirty=False,
            preserve_previous=True,
            key_override=DocumentKey.asset(DocumentKind.PREFAB, guid),
        )
        roots = _get_scene_root_objects(new_scene)
        if roots:
            SelectionService.instance().select_scene_object(
                roots[0].id,
                owner_id="hierarchy",
                reason="enter_prefab_mode",
                record_history=False,
            )
        if not preserve_undo_history:
            self._retire_scene_history(self._scene_history_owners((self._previous_scene_document_id,)))

        if self._on_scene_changed:
            self._on_scene_changed()
        return True

    def _commit_prefab_mode_transition(self, outgoing_scene, publish):
        """Retain the outgoing native world until the incoming graph is published.

        Scene retention detaches its component/physics residency without destroying
        objects. Failure restores those same objects; no author callbacks are run
        a second time to reconstruct the old world.
        """
        from infernux.lib import SceneManager
        from infernux.engine.component_restore import deserialize_scene_document_transactionally
        from infernux.renderstack.render_stack import RenderStack

        sm = SceneManager.instance()
        previous_stack = RenderStack.instance(outgoing_scene)
        self._prepare_native_scene_swap()
        RenderStack.clear_active_instance(outgoing_scene)
        try:
            if not deserialize_scene_document_transactionally(
                outgoing_scene,
                _empty_scene_document(outgoing_scene.name),
                asset_database=self._asset_database,
                clear_registries=True,
                after_publish=publish,
            ):
                raise RuntimeError("Prefab Mode scene transition was rejected.")
        except Exception:
            sm.set_active_scene(outgoing_scene)
            if previous_stack is not None:
                RenderStack.activate_instance(previous_stack, outgoing_scene)
            raise

    def capture_prefab_mode_document(self):
        """Capture live values and draft inheritance intent in one source domain."""
        from infernux.lib import SceneManager
        from infernux.engine.component_restore import serialize_game_object_document_authoritatively
        from infernux.engine.prefab_manager import _serialize_prefab_snapshot, _make_prefab_baseline
        from infernux.engine.prefab_variant import edit_variant_document

        if not self.is_prefab_mode:
            raise RuntimeError("Prefab draft requires an open Prefab Mode")
        roots = _get_scene_root_objects(SceneManager.instance().get_active_scene())
        if len(roots) != 1:
            raise RuntimeError("Prefab Mode requires exactly one root object")
        snapshot = serialize_game_object_document_authoritatively(roots[0])
        authored = copy.deepcopy(snapshot)
        authored["prefab_source"] = _make_prefab_baseline(self.prefab_envelope["root_object"])
        document, objects, components = _serialize_prefab_snapshot(
            authored, source_canvas_name=self.prefab_envelope.get("source_canvas_name", ""),
            next_local_id=self.prefab_envelope["next_local_id"],
            next_component_id=self.prefab_envelope["next_component_id"])
        if "variant" in self.prefab_envelope:
            previous = copy.deepcopy(self.prefab_envelope)
            previous["variant"]["property_overrides"] = copy.deepcopy(self._prefab_variant_overrides)
            document = edit_variant_document(previous, document)
        return document, snapshot, objects, components

    def exit_prefab_mode(self):
        """Resolve the Prefab document, then schedule its deferred exit."""
        return self._request_prefab_exit()

    def _request_prefab_exit(
        self,
        on_complete: Optional[Callable[[], None]] = None,
        *,
        preserve_undo_history: bool = False,
    ) -> bool:
        """Route every Prefab replacement through the shared close transaction."""
        if not self.is_prefab_mode:
            return False

        from infernux.engine.ui.dirty_panel_confirmation import (
            DirtyPanelConfirmationCoordinator,
        )

        return DirtyPanelConfirmationCoordinator.instance().request_document_replace(
            self.document_id,
            on_complete=lambda: self._schedule_prefab_exit(
                on_complete,
                preserve_undo_history=preserve_undo_history,
            ),
        )

    def _schedule_prefab_exit(
        self,
        on_complete: Optional[Callable[[], None]] = None,
        *,
        preserve_undo_history: bool = False,
    ) -> bool:
        """Schedule exit from Prefab Mode on a later frame.

        Uses ``DeferredTaskRunner`` instead of ``poll_deferred_load`` so the
        exit cannot be consumed again later in the same GUI frame. This avoids
        tearing down the prefab scene while its resources may still be in use
        by the just-submitted frame.
        """
        if not self.is_prefab_mode:
            return False
        if self._deferred_exit_prefab:
            return False

        from infernux.engine.deferred_task import DeferredTaskRunner

        runner = DeferredTaskRunner.instance()
        if runner.is_busy:
            Debug.log_warning("Cannot exit Prefab Mode: a deferred task is already running")
            return False

        self._deferred_exit_prefab = True
        self._post_prefab_exit_callback = on_complete
        submitted = runner.submit(
            "Exit Prefab Mode",
            [
                (
                    "Exiting Prefab Mode...",
                    0.6,
                    lambda: self._run_deferred_exit_prefab_task(
                        preserve_undo_history=preserve_undo_history,
                    ),
                )
            ],
        )
        if not submitted:
            self._deferred_exit_prefab = False
            self._post_prefab_exit_callback = None
        return bool(submitted)

    def _run_deferred_exit_prefab_task(
        self,
        *,
        preserve_undo_history: bool = False,
    ):
        """DeferredTaskRunner step wrapper for prefab-mode exit."""
        self._deferred_exit_prefab = False
        callback = self._post_prefab_exit_callback
        self._post_prefab_exit_callback = None
        succeeded = bool(
            self._do_exit_prefab_mode(
                preserve_undo_history=preserve_undo_history,
            )
        )
        if succeeded and callable(callback):
            callback()
        return succeeded

    def _do_exit_prefab_mode(self, preserve_undo_history: bool = False):
        """Internal: perform the actual Prefab Mode exit (called by poll_deferred_load)."""
        if not self.is_prefab_mode:
            return False

        from infernux.lib import SceneManager
        from infernux.engine.component_restore import deserialize_scene_document_transactionally

        sm = SceneManager.instance()
        prefab_scene = self._prefab_mode_scene
        scene = self._previous_scene
        if prefab_scene is None or scene is None or self._previous_scene_document is None:
            raise RuntimeError("Cannot exit Prefab Mode: its scene or restore document is unavailable.")

        def publish_previous_scene():
            # Keep the Scene bound to its existing authoring document. Source
            # synchronization belongs to this publication too: its component
            # callbacks must succeed before either old world can be retired.
            sm.set_active_scene(scene)
            if not deserialize_scene_document_transactionally(
                scene,
                self._previous_scene_document,
                asset_database=self._asset_database,
                clear_registries=True,
                after_publish=lambda: self.sync_all_prefab_instances(scene),
            ):
                raise RuntimeError("Cannot exit Prefab Mode: previous scene transaction failed.")

        self._commit_prefab_mode_transition(prefab_scene, publish_previous_scene)
        sm.unload_scene(prefab_scene)

        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        prefab_document_id = self._scene_document_id
        previous_document_id = self._previous_scene_document_id
        self.is_prefab_mode = False
        self.prefab_mode_guid = ""
        self.prefab_mode_path = None
        self._current_scene_path = self._previous_scene_path
        if previous_document_id and registry.get(previous_document_id) is not None:
            self._scene_document_id = previous_document_id
        else:
            self._replace_scene_document(
                kind="scene",
                resource_path=self._current_scene_path or "",
                title=(
                    os.path.splitext(os.path.basename(self._current_scene_path))[0]
                    if self._current_scene_path
                    else DEFAULT_SCENE_NAME
                ),
                dirty=False,
            )
        self.prefab_envelope = {}
        self._prefab_variant_overrides = []
        self._prefab_mode_scene = None
        self._prefab_entry_document = None
        self._previous_scene_document = None
        self._previous_scene = None
        self._previous_scene_document_id = ""
        self._previous_scene_path = None
        prefab_document = registry.get(prefab_document_id)
        if not preserve_undo_history and prefab_document is not None:
            self._retire_scene_history((prefab_document.stable_id,))
        if prefab_document is not None and not prefab_document.view_ids:
            registry.unregister(prefab_document_id)

        if self._on_scene_changed:
            self._on_scene_changed()
        return True

    @staticmethod
    def _refresh_prefab_instances(scene, prefab_guid: str, prefab_path: str,
                                  asset_database=None):
        """Merge source changes against each instance's persisted baseline."""
        from infernux.engine.prefab_manager import _read_resolved_prefab_document, _make_prefab_baseline
        from infernux.engine.prefab_overrides import (
            _snapshot_linked_instances, _propagate_applied_prefab,
        )

        updated_root = _read_resolved_prefab_document(prefab_path, asset_database)["root_object"]
        snapshots = [
            snapshot for snapshot in _snapshot_linked_instances(scene, prefab_guid, base_root=updated_root)
            if snapshot[1].get("prefab_source") != _make_prefab_baseline(
                updated_root, previous=snapshot[1].get("prefab_source"),
            )
        ]
        if not snapshots:
            return False
        if not _propagate_applied_prefab(None, updated_root, snapshots, prefab_guid, asset_database):
            raise RuntimeError(f"Failed to synchronize prefab instances: {prefab_path}")
        return True

    def sync_all_prefab_instances(self, scene=None):
        """Sync every prefab instance in *scene* to its published source.

        Called after scene load and after exiting Prefab Mode so that all
        prefab instances reflect the most recent prefab files.  When no
        scene is supplied, refresh every resident world rather than silently
        limiting source propagation to the active scene.  The explicit scene
        form remains available for a scene-load transaction that is not yet
        part of the resident-world list.
        """
        if not self._asset_database:
            return
        if scene is None:
            from infernux.engine.prefab_overrides import _loaded_prefab_scenes
            scenes = tuple(_loaded_prefab_scenes())
        else:
            scenes = (scene,)
        if scenes:
            self._published_prefab_sources.update(self._sync_prefab_scenes(scenes))

    def sync_prefab_dependents(self, source_guid):
        """Publish an external source revision into affected open worlds only."""
        from infernux.engine.play_mode import PlayModeManager
        from infernux.engine.prefab_variant import dependent_variant_guids
        from infernux.engine.prefab_overrides import _loaded_prefab_scenes
        from infernux.lib import SceneManager

        if not source_guid or self._asset_database is None:
            return
        affected = {source_guid, *dependent_variant_guids(source_guid, self._asset_database)}
        editing = SceneManager.instance().get_active_scene() if self.is_prefab_mode else None
        scenes = [scene for scene in _loaded_prefab_scenes() if scene is not editing
                  and any(obj.prefab_root and obj.prefab_guid in affected for obj in scene.get_all_objects())]
        play = PlayModeManager.instance()
        pending = play._prefab_sources_during_play if play and (play.is_playing or play.is_restoring) else None
        sources = self._sync_prefab_scenes(scenes, affected_guids=affected, retain_sources=True)
        self._published_prefab_sources.update(sources)
        if pending is not None:
            pending.update(sources)

    def sync_restored_prefab_instance(self, root):
        """Catch up a restored link with sources accepted during its absence."""
        if root.prefab_guid in self._published_prefab_sources:
            self._sync_prefab_roots([(root.scene, (root,))], self.resolve_published_prefabs)

    def resolve_published_prefabs(self, document):
        """Rebase a history snapshot against accepted assets, without disk reads."""
        from infernux.lib import GameObject
        from infernux.engine.prefab_overrides import resolve_scene_prefab_documents

        sources = self._published_prefab_sources
        if not sources:
            return document
        return resolve_scene_prefab_documents(
            document, lambda guid: sources[guid]["root_object"], reserve_ids=GameObject._reserve_document_ids,
            affected_guids=sources.keys(), follow_nested_sources=False,
        )

    def _sync_prefab_scenes(self, scenes, *, affected_guids=None, source_documents=None, retain_sources=False):
        from infernux.lib import GameObject
        from infernux.engine.prefab_manager import _prefab_source_loader
        from infernux.engine.prefab_overrides import resolve_scene_prefab_documents

        sources = dict(source_documents or {})
        load = _prefab_source_loader(
            self._asset_database, sources, self._published_prefab_sources,
            refresh=affected_guids or (),
        )

        if retain_sources:
            # Keep accepted sources even when no instance is currently linked.
            for guid in affected_guids:
                load(guid)

        def resolve(document):
            return resolve_scene_prefab_documents(
                document, lambda guid: load(guid)["root_object"], reserve_ids=GameObject._reserve_document_ids,
                affected_guids=affected_guids,
            )

        def _prefab_candidate_roots(scene):
            get_prefab_roots = getattr(scene, "_get_roots_containing_prefab_instances", None)
            if callable(get_prefab_roots):
                return get_prefab_roots()
            return _get_scene_root_objects(scene)

        batches = [
            (scene, roots)
            for scene in scenes
            if (roots := tuple(_prefab_candidate_roots(scene)))
        ]
        if batches:
            self._sync_prefab_roots(batches, resolve)
        return sources

    def _sync_prefab_roots(self, root_batches, resolve):
        from infernux.engine.component_restore import serialize_game_object_document_authoritatively
        from infernux.engine.prefab_overrides import _prepare_prefab_instance_update, _publish_applied_prefab

        prepared_updates, originals, changed_worlds = [], [], []
        try:
            for scene, roots in root_batches:
                before = {"objects": [serialize_game_object_document_authoritatively(root) for root in roots]}
                after = resolve(before)
                for obj, old, new in zip(roots, before["objects"], after["objects"]):
                    if old == new:
                        continue
                    prepared = _prepare_prefab_instance_update(obj, old, new, self._asset_database)
                    originals.append((obj, old))
                    prepared_updates.append((obj, new, prepared))
                    changed_worlds.append(scene.world_id)
        except Exception:
            for _obj, _document, prepared in prepared_updates:
                prepared.discard()
            raise
        if not _publish_applied_prefab(prepared_updates):
            rollback = []
            try:
                for obj, old in originals:
                    current = serialize_game_object_document_authoritatively(obj)
                    if current != old:
                        rollback.append((obj, old, _prepare_prefab_instance_update(
                            obj, current, old, self._asset_database,
                        )))
            except Exception:
                for _obj, _document, prepared in rollback:
                    prepared.discard()
                raise
            if not _publish_applied_prefab(rollback):
                raise RuntimeError("Failed to restore scene Prefab instances after publication failure")
            raise RuntimeError("Failed to synchronize scene Prefab instances")
        from infernux.engine.interaction import DocumentRegistry
        for world_id in dict.fromkeys(changed_worlds):
            document_id = self.document_id_for_scene(world_id)
            if document_id:
                DocumentRegistry.instance().mark_changed(document_id)

