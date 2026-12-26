"""Formal controller boundary for document-backed authoring views."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import weakref
from typing import Any

from infernux.core.document_store import submit_document_text

from .documents import (
    DocumentActionResult,
    DocumentActionStatus,
    DocumentIdentityKind,
    DocumentKey,
    DocumentRegistry,
    SaveTicketStatus,
)


@dataclass(frozen=True, slots=True)
class AuthoringAssetSnapshot:
    """Immutable source snapshot submitted by a manual authoring document."""

    target_path: str
    source_text: str
    content_token: str
    title: str
    payload: Any = None
    submit_write: Callable[..., Any] | None = None


@dataclass(slots=True)
class _PendingAuthoringWrite:
    io_ticket: Any
    save_ticket_id: str
    snapshot: AuthoringAssetSnapshot
    save_as: bool
    finishing: bool = False


class AuthoringDocumentController:
    """Expose document operations without registering a Panel as authority.

    Domain models are still rendered by their owning view, but the registry,
    save coordinator, and undo commands communicate only through this explicit
    controller contract. This prevents private Panel fields from becoming an
    accidental cross-system API.
    """

    autosave_on_close = False

    def __init__(self, view: Any) -> None:
        if view is None:
            raise TypeError("authoring document controller requires a view")
        self._view_ref = weakref.ref(view)
        self._resource_owner = None
        self._pending_writes: dict[int, _PendingAuthoringWrite] = {}
        self._publication_error = ""
        # The dialog owns a save session, not the lifetime of an IO attempt.
        # A failed attempt stays terminal while the same dialog may retry.
        self._save_as_ticket_id = ""

    @property
    def view(self) -> Any:
        view = self._view_ref()
        if view is None:
            raise RuntimeError("authoring document view is no longer available")
        return view

    def _call(self, method_name: str, *args, **kwargs):
        method = getattr(self.view, method_name, None)
        if not callable(method):
            raise RuntimeError(
                f"authoring document view has no {method_name!r} contract"
            )
        return method(*args, **kwargs)

    def save(self, *, ticket, save_as: bool = False):
        if callable(getattr(self.view, "capture_authoring_save_snapshot", None)):
            target = str(ticket.resource_path or "")
            if save_as or not target:
                return self._call("request_authoring_save_as", ticket)
            return self.continue_save_to_resource(ticket.ticket_id, target)
        return self._call("save", ticket=ticket, save_as=save_as)

    @property
    def publication_error(self) -> str:
        return self._publication_error

    # ------------------------------------------------------------------
    # Save-as target selection (stage A; IO publication stays in
    # continue_save_to_resource / poll_pending_writes below)
    # ------------------------------------------------------------------

    @property
    def has_save_as(self) -> bool:
        return bool(self._save_as_ticket_id)

    def begin_save_as(self, ticket, show_dialog: Callable[[], bool]) -> DocumentActionResult:
        """Bind one dialog to its document before the user chooses a target."""
        self._save_as_ticket_id = ticket.ticket_id
        if show_dialog():
            return DocumentActionResult(DocumentActionStatus.PENDING)
        self._save_as_ticket_id = ""
        return DocumentActionResult(
            DocumentActionStatus.REJECTED,
            "no project root is available",
        )

    def cancel_pending_save(self) -> None:
        """Cancel the pending save-as ticket exactly once."""
        ticket_id = self._save_as_ticket_id
        self._save_as_ticket_id = ""
        if not ticket_id:
            return
        DocumentRegistry.instance().complete_save(
            ticket_id,
            success=False,
            cancelled=True,
            message="save was cancelled",
        )

    def confirm_save_as(self, resource_path: str) -> DocumentActionResult:
        """Submit one user confirmation; retry failed IO without reopening UI."""
        registry = DocumentRegistry.instance()
        anchor = registry.get_save_ticket(self._save_as_ticket_id)
        document = self._save_document(anchor) if anchor is not None else None
        if document is None:
            self.cancel_pending_save()
            return DocumentActionResult(DocumentActionStatus.REJECTED, "the Save As document is no longer open")
        if anchor.is_pending:
            result = self.continue_save_to_resource(anchor.ticket_id, resource_path)
        elif anchor.status is SaveTicketStatus.FAILED:
            # This entry retains the registry's capability, snapshot and target
            # checks, but does not try to activate the already-open dialog.
            if registry.active_save_ticket(document.document_id) is not None:
                return DocumentActionResult(DocumentActionStatus.REJECTED, "a document save is already pending")
            result = registry.request_save_to_resource(document.document_id, resource_path)
        else:
            return DocumentActionResult(DocumentActionStatus.REJECTED, "the Save As session has ended")
        if result.accepted:
            self._save_as_ticket_id = ""
        return result

    def _save_document(self, ticket):
        document = DocumentRegistry.instance().get(ticket.document_id)
        if (document is not None and document.controller is self
                and document.document_id == self.document_id):
            return document
        return None

    def cancel_pending_writes(self) -> None:
        """Retire Editor publication; accepted IO keeps its own worker lifetime."""
        self.cancel_pending_save()
        registry = DocumentRegistry.instance()
        pending, self._pending_writes = self._pending_writes, {}
        for write in pending.values():
            registry.complete_save(write.save_ticket_id, success=False, cancelled=True,
                                   message="the authoring document was closed")

    def continue_save_to_resource(
        self,
        save_ticket_id: str,
        resource_path: str,
    ) -> DocumentActionResult:
        """Capture and submit one immutable authoring snapshot without blocking UI."""
        registry = DocumentRegistry.instance()
        ticket = registry.get_save_ticket(str(save_ticket_id or ""))
        if ticket is None or not ticket.is_pending:
            return DocumentActionResult(
                DocumentActionStatus.REJECTED,
                "the authoring save ticket is no longer pending",
            )
        if self._save_document(ticket) is None:
            return DocumentActionResult(DocumentActionStatus.REJECTED, "the save belongs to another document")
        if any(write.save_ticket_id == ticket.ticket_id for write in self._pending_writes.values()):
            return DocumentActionResult(DocumentActionStatus.PENDING)
        target = str(resource_path or "").strip()
        if not target:
            return DocumentActionResult(
                DocumentActionStatus.REJECTED,
                "the authoring save target is missing",
            )
        try:
            snapshot = self._call("capture_authoring_save_snapshot", target)
        except Exception as exc:
            message = str(exc) or f"{type(exc).__name__} during authoring save"
            from infernux.debug import Debug

            Debug.log_error(f"[AuthoringSave] {message}")
            registry.complete_save(
                ticket.ticket_id,
                success=False,
                message=message,
            )
            return DocumentActionResult(DocumentActionStatus.FAILED, message)
        if not isinstance(snapshot, AuthoringAssetSnapshot):
            raise TypeError(
                "capture_authoring_save_snapshot() must return AuthoringAssetSnapshot"
            )
        if not snapshot.target_path or not snapshot.content_token:
            raise ValueError("authoring save snapshot requires a target and content token")
        registry.capture_save_revision(
            ticket.ticket_id,
            content_token=snapshot.content_token,
        )
        try:
            expected_file_state = registry.capture_save_target(
                ticket.ticket_id,
                snapshot.target_path,
            )
            if snapshot.submit_write is None:
                io_ticket = submit_document_text(
                    snapshot.target_path,
                    snapshot.source_text,
                    expected_file_state=expected_file_state,
                )
            else:
                io_ticket = snapshot.submit_write(expected_file_state=expected_file_state)
            try:
                from infernux.core.assets import AssetManager

                AssetManager.register_external_controller_write(
                    snapshot.target_path,
                    io_ticket,
                    document_id=ticket.document_id,
                    content_token=snapshot.content_token,
                )
            except (ImportError, AttributeError, RuntimeError):
                pass
        except Exception as exc:
            registry.complete_save(
                ticket.ticket_id,
                success=False,
                message=str(exc),
            )
            return DocumentActionResult(DocumentActionStatus.FAILED, str(exc))
        self._pending_writes[id(io_ticket)] = _PendingAuthoringWrite(
            io_ticket,
            ticket.ticket_id,
            snapshot,
            bool(ticket.save_as),
        )
        self.poll_pending_writes()
        if ticket.is_pending:
            return DocumentActionResult(DocumentActionStatus.PENDING)
        if ticket.status is SaveTicketStatus.SUCCEEDED:
            return DocumentActionResult(DocumentActionStatus.APPLIED, ticket.message)
        if ticket.status is SaveTicketStatus.CANCELLED:
            return DocumentActionResult(DocumentActionStatus.REJECTED, ticket.message)
        return DocumentActionResult(DocumentActionStatus.FAILED, ticket.message)

    def save_to_resource(self, *, ticket, resource_path: str):
        return self.continue_save_to_resource(ticket.ticket_id, resource_path)

    def poll_pending_writes(self) -> int:
        """Finalize ready writes once, including reentrant asset publications."""
        if not self._pending_writes:
            return 0
        registry = DocumentRegistry.instance()
        completed = 0
        for key, pending in tuple(self._pending_writes.items()):
            if pending.finishing or not pending.io_ticket.is_complete:
                continue
            pending.finishing = True
            completed += 1
            try:
                self._finish_write(pending, registry)
            except Exception as exc:
                self._publication_error = str(exc)
                registry.complete_save(pending.save_ticket_id, success=False, message=str(exc))
            finally:
                self._pending_writes.pop(key, None)
        return completed

    def _finish_write(self, pending: _PendingAuthoringWrite, registry: DocumentRegistry) -> None:
        io_ticket = pending.io_ticket
        ticket = registry.get_save_ticket(pending.save_ticket_id)
        if ticket is None or not ticket.is_pending:
            return
        document = self._save_document(ticket)
        if document is None:
            registry.complete_save(ticket.ticket_id, success=False, cancelled=True,
                                   message="the authoring document closed before publication")
            return
        status = str(getattr(io_ticket, "status", "") or "").casefold()
        if status != "succeeded":
            message = str(getattr(io_ticket, "error", "") or "").strip()
            conflict = "changed outside the editor" in message.casefold()
            registry.complete_save(
                ticket.ticket_id,
                success=False,
                cancelled=status == "cancelled",
                conflict=conflict,
                message=message or f"authoring asset persistence {status or 'failed'}",
            )
            return

        self._publication_error = ""
        publication_start_revision = document.revision
        publication = self._call("publish_authoring_save_snapshot", pending.snapshot)
        if publication:
            self._publication_error = str(publication)

        if not ticket.is_pending:
            return
        published_document = self._save_document(ticket)
        if (
            not self._publication_error
            and published_document is not None
            and published_document.revision != publication_start_revision
        ):
            registry.mark_save_publication_bookkeeping(ticket.ticket_id)

        document = published_document
        if document is None:
            registry.complete_save(
                ticket.ticket_id,
                success=False,
                cancelled=True,
                message="the authoring document closed before publication",
            )
            return
        if self._publication_error:
            registry.complete_save(
                ticket.ticket_id,
                success=False,
                message=self._publication_error,
            )
            return
        current_token = str(
            self._call("current_authoring_content_token") or ""
        )
        key_update = None
        if (
            pending.save_as
            or not document.resource_path
            or document.key.identity_kind is DocumentIdentityKind.SESSION
        ):
            try:
                from infernux.core.assets import AssetManager

                database = AssetManager.require_asset_database()
                asset_guid = str(
                    database.get_guid_from_path(pending.snapshot.target_path) or ""
                ).strip()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                asset_guid = ""
            if not asset_guid:
                registry.complete_save(
                    ticket.ticket_id,
                    success=False,
                    message="saved authoring asset was not registered",
                )
                return
            key_update = DocumentKey.asset(document.kind, asset_guid)
        committed_state = getattr(io_ticket, "committed_file_state", None)
        if committed_state is not None:
            try:
                from infernux.core.document_store import DocumentStore

                DocumentStore.record_self_write_state(
                    pending.snapshot.target_path,
                    committed_state,
                )
            except (ImportError, AttributeError, RuntimeError):
                pass
        registry.complete_save(
            ticket.ticket_id,
            success=True,
            key=key_update,
            resource_path=pending.snapshot.target_path,
            title=pending.snapshot.title,
            content_token=current_token,
            committed_file_state=committed_state,
            message=self._publication_error,
        )

    def poll_save(self, ticket):
        self.poll_pending_writes()
        current = DocumentRegistry.instance().get_save_ticket(ticket.ticket_id)
        if current is None or current.is_pending:
            return None
        return current.status.value == "succeeded"

    def discard(self, *, document_id: str):
        return self._call("discard", document_id=document_id)

    def reload_from_resource(self, *, document_id: str, resource_path: str):
        del document_id
        return self._open_resource(resource_path)

    def resource_moved(
        self,
        *,
        document_id: str,
        source_path: str,
        destination_path: str,
        guid: str,
    ):
        return self._call(
            "resource_moved",
            document_id=document_id,
            source_path=source_path,
            destination_path=destination_path,
            guid=guid,
        )

    def capture_document_restore_state(self, document_id: str):
        return self._call("capture_document_restore_state", document_id)

    def restore_document_restore_state(self, state) -> None:
        self._call("restore_document_restore_state", state)

    def open_resource_immediate(self, resource_path: str) -> bool:
        """Load one resource after DocumentOpenService approved replacement."""
        result = self._open_resource(resource_path)
        return result.accepted if isinstance(result, DocumentActionResult) else result

    def _open_resource(self, resource_path: str) -> bool | DocumentActionResult:
        result = self._call("open_document_resource_immediate", str(resource_path or ""))
        return result if isinstance(result, DocumentActionResult) else bool(result)

    def capture_authoring_snapshot(self):
        return self._call("capture_authoring_snapshot")

    @property
    def document_id(self) -> str:
        return self.view.document_id

    def bind_resource_document(self, document_id: str) -> None:
        self._resource_owner = self.view
        self._resource_owner.document_id = document_id

    def capture_document(self) -> dict:
        return self._call("capture_resource_document")

    @property
    def resource(self):
        return self.view.resource

    def restore_document(self, document: dict, revision=None) -> None:
        self._call("restore_resource_document", document)
        if revision is not None:
            DocumentRegistry.instance().restore_content_revision(self.document_id, revision)

    def apply_document(self, document: dict, *, view_id: str, edit_key: str, description: str) -> bool:
        from .authoring_mutations import AuthoringMutationService

        return AuthoringMutationService.require().apply(
            self.document_id,
            description,
            lambda: self.restore_document(document),
            view_id=view_id,
            merge_key=f"resource:{edit_key}",
        )

    def restore_authoring_snapshot(self, state) -> None:
        self._call("restore_authoring_snapshot", state)

    def capture_graph_diff_checkpoint(self):
        return self._call("capture_graph_diff_checkpoint")

    def restore_graph_diff_checkpoint(self, checkpoint) -> None:
        self._call("restore_graph_diff_checkpoint", checkpoint)

    def apply_diff(self, diff) -> None:
        self._call("apply_diff", diff)

    def on_graph_diff_applied(self, diff) -> None:
        self._call("on_graph_diff_applied", diff)

    def timeline_authoring_model(self):
        return self._call("timeline_authoring_model")

    def on_timeline_authoring_applied(self) -> None:
        self._call("on_timeline_authoring_applied")


__all__ = ["AuthoringAssetSnapshot", "AuthoringDocumentController"]
