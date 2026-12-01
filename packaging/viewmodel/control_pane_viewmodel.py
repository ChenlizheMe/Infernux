import os
import sys
import uuid
from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QFileDialog
)
from PySide6.QtCore import QThread, Signal, Slot, QObject, QTimer, Qt
from model.project_model import ProjectModel
from hub_utils import HubLaunchContext, is_project_open, write_project_lock, remove_project_lock
from project_paths import ProjectPathError
from project_python_runtime import project_runtime_executable, project_runtime_exists, project_venv_executable
from i18n import tr
from view import dialogs
from view.forge import toast
import time


class CustomProgressDialog(QDialog):
    """Launch-sequence checklist driven by the real creation status messages."""

    # (step label, status-message prefixes that belong to that step)
    STEPS = (
        ("Project folders and templates", ("Creating project folders", "Finalizing project")),
        ("Private Python runtime", ("Creating project virtual environment", "Checking managed Python",
                                    "Copying Python runtime", "Copying bundled Python",
                                    "Extracting bundled Python")),
        ("Engine files", ("Validating the current development environment", "Checking the project runtime",
                          "Installing Infernux engine files", "Validating project runtime")),
        ("Default libraries", ("Installing default project libraries",)),
        ("Editor settings", ("Writing project editor settings",)),
    )

    def __init__(self, parent=None, title=None, steps=None):
        super().__init__(parent)
        from view.forge import HazardStripe, SegmentMeter, StatusLed, mono_label
        self.setWindowTitle(title or tr("Initializing"))
        self.setWindowModality(Qt.WindowModal)
        self.setFixedWidth(460)
        self.steps = steps or self.STEPS

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(HazardStripe(5))
        layout = QVBoxLayout()
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(10)
        outer.addLayout(layout)
        head = QHBoxLayout()
        head.addWidget(mono_label(tr("CREATION SEQUENCE"), "pageKicker", spacing=1.6))
        head.addStretch()
        self._clock = mono_label("T+00:00", "monoValue", spacing=1.0)
        head.addWidget(self._clock)
        layout.addLayout(head)
        heading = QLabel(tr("Preparing project..."))
        heading.setObjectName("dialogTitle")
        layout.addWidget(heading)
        self.meter = SegmentMeter(height=6)
        self.meter.set_fraction(None)
        layout.addWidget(self.meter)
        layout.addSpacing(4)

        self._steps = []
        for index, (label, _prefixes) in enumerate(self.steps, start=1):
            row = QHBoxLayout()
            row.setSpacing(10)
            led = StatusLed("idle")
            row.addWidget(led, 0, Qt.AlignmentFlag.AlignVCenter)
            number = mono_label(f"{index:02d}", "monoMeta", spacing=0.6)
            row.addWidget(number)
            text = QLabel(tr(label))
            text.setObjectName("settingsDescription")
            row.addWidget(text, 1)
            state = mono_label("", "monoMeta", spacing=1.0)
            row.addWidget(state)
            layout.addLayout(row)
            self._steps.append((led, text, state))
        layout.addSpacing(4)
        self.label = QLabel(tr("Preparing project..."))
        self.label.setObjectName("cardPath")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.progress_bar = self.meter
        self._current = -1
        self._started = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(1000)
        self._advance_to(0)

    def _tick(self):
        elapsed = int(time.monotonic() - self._started)
        self._clock.setText(f"T+{elapsed // 60:02d}:{elapsed % 60:02d}")

    def _advance_to(self, index: int):
        if index <= self._current:
            return
        self._current = index
        for position, (led, _text, state) in enumerate(self._steps):
            if position < index:
                led.set_kind("ok")
                state.setText(tr("DONE"))
            elif position == index:
                led.set_kind("busy")
                state.setText(tr("RUNNING"))
            else:
                led.set_kind("idle")
                state.setText("")
        self.meter.set_fraction(None)

    def set_status(self, message: str):
        self.label.setText(tr(message))
        for index, (_label, prefixes) in enumerate(self.steps):
            if any(message.startswith(prefix) for prefix in prefixes):
                self._advance_to(index)
                break

    def reject(self):
        # Initialization cannot be cancelled halfway through runtime publication.
        pass

    def done(self, _result):
        pass

    def closeEvent(self, event):
        event.ignore()

    def finish(self):
        self.timer.stop()
        super().done(QDialog.Accepted)


class InitProjectWorker(QObject):
    """Worker that runs project initialization on a background thread."""
    progress = Signal(str)
    finished = Signal()
    error = Signal(str)

    def __init__(self, model, name, path, engine_version="", *, project_id=""):
        super().__init__()
        self.model = model
        self.name = name
        self.path = path
        self.engine_version = engine_version
        self.project_id = project_id
        self.project_dir = ""
        self.error_message = ""

    def run(self):
        try:
            if self.project_id:
                self.model.replace_project_runtime(self.path, self.engine_version, on_status=self.progress.emit)
                self.project_dir = self.path
            else:
                self.project_dir = self.model.init_project_folder(
                    self.name,
                    self.path,
                    self.engine_version,
                    on_status=self.progress.emit,
                )
        except Exception as exc:
            self.error_message = str(exc)
            self.error.emit(self.error_message)
            return
        self.finished.emit()




class LaunchPreparationWorker(QObject):
    """Prepare a project runtime without blocking the Hub event loop."""

    progress = Signal(str, int)
    finished = Signal(str)
    error = Signal(str)

    def __init__(self, model, version_manager, project_path: str, launch_context=None):
        super().__init__()
        self.model = model
        self.version_manager = version_manager
        self.project_path = project_path
        self.launch_context = launch_context or HubLaunchContext.current()
        self.lock_token = uuid.uuid4().hex
        self.editor_runtime = None
        self.uses_project_runtime = False
        self.reuses_project_venv = False

    def run(self):
        reserved = False
        try:
            project_path = self.project_path
            if not os.path.isdir(project_path):
                raise RuntimeError(
                    f"The project folder could not be found:\n{project_path}\n\n"
                    "Remove this entry from Hub, then use Open Existing to register its new location."
                )
            if is_project_open(project_path):
                raise RuntimeError(
                    "The project is already open in Infernux and cannot be opened again:\n"
                    f"{project_path}"
                )

            # The pre-check is presentation only. This atomic reservation owns
            # runtime preparation as well as the subsequent editor launch.
            write_project_lock(project_path, os.getpid(), self.lock_token, "editor", "preparing")
            reserved = True

            if os.path.lexists(os.path.join(project_path, ".venv")):
                python_exe = project_venv_executable(project_path)
                if not os.path.isfile(python_exe):
                    raise RuntimeError(tr("Restore the project's Python executable at {path} before launching.",
                                          path=python_exe))
                self.reuses_project_venv = True
                self.uses_project_runtime = self.launch_context.uses_installed_versions
                self.progress.emit("Using project virtual environment...", 9)
                self.finished.emit(python_exe)
                return

            self.progress.emit("Checking engine version...", 4)
            python_version = ProjectModel.get_project_python_version(project_path)
            pinned_version = (
                self.version_manager.read_project_version(project_path)
                if self.version_manager
                else ""
            )
            self.uses_project_runtime = project_runtime_exists(project_path, python_version)
            if self.uses_project_runtime:
                python_exe = project_runtime_executable(project_path, python_version)
                if not os.path.isfile(python_exe):
                    raise RuntimeError(tr("Restore the project's Python executable at {path} before launching.",
                                          path=python_exe))
                self.progress.emit("Using project runtime...", 9)
            elif self.launch_context.uses_installed_versions:
                if not pinned_version:
                    raise RuntimeError(
                        "This project does not pin an Infernux engine version.\n\n"
                        "Commit .infernux-version with the project before opening it "
                        "from an installed Hub."
                    )
                if self.version_manager is None or not self.version_manager.is_installed(pinned_version, python_version):
                    raise RuntimeError(
                        f"Infernux {pinned_version} for Python {python_version} is "
                        f"required by this project. Open {tr('Installs')} and install "
                        "that exact engine/Python combination before launching."
                    )
                self.progress.emit("Preparing project runtime...", 8)
                self.model._provision_project_runtime(
                    project_path,
                    pinned_version,
                    on_status=lambda message: self.progress.emit(message, 9),
                )
                self.model._create_vscode_workspace(project_path)
                python_exe = project_runtime_executable(project_path, python_version)
                self.uses_project_runtime = True
            else:
                self.progress.emit("Using current development environment...", 7)
                python_exe = sys.executable
                self.progress.emit("Updating editor integration...", 9)
                self.model._create_vscode_workspace(project_path)

            if self.uses_project_runtime and sys.platform == "win32":
                from python_execution import editor_python_runtime, python_executable_path, requires_short_windows_host

                if requires_short_windows_host(python_executable_path(python_exe)):
                    self.editor_runtime = editor_python_runtime(
                        python_exe, self.model.runtime_manager.get_runtime_path(python_version)
                    )
        except Exception as exc:
            detail = str(exc)
            if reserved:
                try:
                    remove_project_lock(self.project_path, self.lock_token)
                except Exception as cleanup_error:
                    detail += f"\nProject reservation release failed: {cleanup_error}"
            self.error.emit(detail)
            return
        self.finished.emit(python_exe)


class ControlPaneViewModel(QObject):
    def __init__(
        self,
        model,
        project_list,
        version_manager=None,
        runtime_manager=None,
        launch_context=None,
    ):
        super().__init__()
        self.model = model
        self.project_list = project_list
        self.version_manager = version_manager
        self.runtime_manager = runtime_manager
        self.launch_context = launch_context or HubLaunchContext.current()
        self._launch_thread = None
        self._launch_worker = None
        self._launch_splash = None
        self._creation_thread = None
        self._creation_worker = None
        self._creation_dialog = None

    def launch_project(self, parent):
        record = self.project_list.get_selected_record()
        if record is None:
            dialogs.warning(parent, tr("No Selection"), tr("Please select a project to launch."))
            return

        if self._launch_thread is not None and self._launch_thread.isRunning():
            if self._launch_splash is not None:
                self._launch_splash.show()
                self._launch_splash.raise_()
            return

        project_name = record.name
        project_path = record.path
        
        from splash_screen import EngineSplashScreen
        from hub_resources import ICON_PATH

        try:
            pinned = self.version_manager.read_project_version(project_path) if self.version_manager else ""
        except OSError:
            pinned = ""
        from version_manager import display_release
        detail = "  ·  ".join(part for part in (f"INFERNUX {display_release(pinned)}" if pinned else "", project_path) if part)
        splash = EngineSplashScreen(ICON_PATH, project_name, parent=None, detail=detail)
        splash.show()
        self._splash = splash
        self._launch_splash = splash

        self._launch_python_exe = ""
        self._launch_error = ""
        self._launch_thread = QThread()
        self._launch_worker = LaunchPreparationWorker(
            self.model,
            self.version_manager,
            project_path,
            self.launch_context,
        )
        self._launch_worker.moveToThread(self._launch_thread)

        def store_python_exe(python_exe: str):
            self._launch_python_exe = python_exe

        def store_error(message: str):
            self._launch_error = message

        def finish_preparation():
            error = self._launch_error
            python_exe = self._launch_python_exe
            worker = self._launch_worker
            thread = self._launch_thread
            self._launch_error = ""
            self._launch_python_exe = ""
            self._launch_worker = None
            self._launch_thread = None

            if error:
                splash.show_preparation_failure(error)
            elif python_exe:
                from engine_wheel import editor_launch_script

                project_runtime = worker.uses_project_runtime
                runtime_env = {
                    "PYTHONHOME": None,
                    "PYTHONPATH": None,
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONSAFEPATH": "1",
                    "INFERNUX_NATIVE_MODULE_DIR": None,
                    "INFERNUX_GPU_JIT_VENDOR_DIR": None,
                } if project_runtime else None
                if worker.reuses_project_venv:
                    scripts = os.path.dirname(python_exe)
                    runtime_env = {
                        **(runtime_env or {}),
                        "PYTHONHOME": None,
                        "VIRTUAL_ENV": os.path.dirname(scripts),
                        "PATH": scripts + os.pathsep + os.environ.get("PATH", ""),
                    }
                splash.launch(
                    python_exe,
                    editor_launch_script(
                        installed=project_runtime,
                        prepare_dependencies=not worker.reuses_project_venv,
                    ),
                    project_path,
                    detached=self.launch_context.uses_installed_versions,
                    extra_env=runtime_env,
                    lock_token=worker.lock_token,
                    runtime=worker.editor_runtime,
                )

            if worker is not None:
                worker.deleteLater()
            if thread is not None:
                thread.deleteLater()

        self._launch_cleanup_timer = QTimer()
        self._launch_cleanup_timer.setSingleShot(True)
        self._launch_cleanup_timer.setInterval(0)
        self._launch_cleanup_timer.timeout.connect(finish_preparation)

        self._launch_thread.started.connect(self._launch_worker.run)
        self._launch_worker.progress.connect(splash.set_preparation_status)
        self._launch_worker.finished.connect(store_python_exe)
        self._launch_worker.finished.connect(self._launch_thread.quit)
        self._launch_worker.error.connect(store_error)
        self._launch_worker.error.connect(self._launch_thread.quit)
        self._launch_thread.finished.connect(self._launch_cleanup_timer.start)

        # Let Qt paint the splash before any runtime preparation begins.
        QTimer.singleShot(0, self._launch_thread.start)

    def open_existing_project(self, parent):
        initial_dir = self.model.db.get_setting("last_open_project_dir", "") if self.model.db else ""
        selected_dir = QFileDialog.getExistingDirectory(
            parent, tr("Open Existing Infernux Project"), initial_dir,
        )
        if selected_dir:
            self.add_project_folder(parent, selected_dir)

    def add_project_folder(self, parent, selected_dir: str):
        """Register an existing project folder (Open button or drag and drop)."""
        try:
            record, info = self.model.register_existing_project(selected_dir)
        except (ProjectPathError, RuntimeError) as exc:
            dialogs.critical(parent, tr("Cannot Open Project"), str(exc), kicker=tr("OPEN PROJECT"))
            return None

        if self.model.db:
            self.model.db.set_setting("last_open_project_dir", os.path.dirname(info.path))
        self.project_list.refresh()
        self.project_list.select_project(record.project_id)

        toast(parent, tr("Added {name} to Hub", name=info.name))
        return record

    def _record_for(self, project_id):
        if project_id:
            return self.model.db.get_project(project_id) if self.model.db else None
        return self.project_list.get_selected_record()

    def remove_project(self, parent, project_id=None):
        record = self._record_for(project_id)
        if record is None:
            dialogs.warning(parent, tr("No Selection"), tr("Please select a project to remove from Hub."))
            return False

        confirmed = dialogs.confirm(
            parent,
            tr("Remove {name} from Hub?", name=record.name),
            tr("Hub forgets this entry. Project files will not be deleted; you can add the folder again at any time."),
            confirm_label=tr("Remove from Hub"),
            destructive=True,
            kicker=tr("REMOVE PROJECT"),
            subject=(record.name, record.path),
        )
        if not confirmed:
            return False

        self.model.remove_project(record.project_id)
        self.project_list.refresh()

        def undo(name=record.name, path=record.path):
            restored = self.model.add_project(name, path)
            self.project_list.refresh()
            if restored is not None:
                self.project_list.select_project(restored.project_id)

        toast(parent, tr("Removed {name} from Hub", name=record.name), "info", action=(tr("Undo"), undo))
        return True

    def relocate_project(self, parent, project_id=None):
        record = self._record_for(project_id)
        if record is None:
            dialogs.warning(parent, tr("No Selection"), tr("Please select a project to relocate."))
            return

        initial_dir = record.path if os.path.isdir(record.path) else os.path.dirname(record.path)
        selected_dir = QFileDialog.getExistingDirectory(
            parent, tr("Relocate Infernux Project"), initial_dir,
        )
        if not selected_dir:
            return

        try:
            relocated, info = self.model.relocate_project(record.project_id, selected_dir)
        except (ProjectPathError, RuntimeError) as exc:
            dialogs.critical(parent, tr("Cannot Relocate Project"), str(exc))
            return

        if self.model.db:
            self.model.db.set_setting("last_open_project_dir", os.path.dirname(info.path))
        self.project_list.refresh()
        self.project_list.select_project(relocated.project_id)
        toast(parent, tr("{name} now points to the new folder", name=info.name))

    def change_engine_version(self, parent, project_id, kind):
        from version_manager import latest_releases, release_update_kind, display_release, hotfix_number
        from view.forge import ForgeComboBox

        if self._creation_dialog is not None:
            self._creation_dialog.show()
            self._creation_dialog.raise_()
            return
        record = self._record_for(project_id)
        if record is None:
            return
        current = self.version_manager.read_project_version(record.path)
        if not current:
            dialogs.warning(parent, tr("Missing Version"), tr("Project engine version is missing"))
            return
        try:
            versions = ([current] if kind == "reinstall" else
                        [version for version in latest_releases(self.version_manager.installed_versions())
                         if release_update_kind(current, version) == kind])
        except ValueError as exc:
            dialogs.warning(parent, tr("Missing Version"), str(exc))
            return
        title = (tr("Reinstall project runtime") if kind == "reinstall" else
                 tr("Update project hotfix") if kind == "hotfix" else tr("Upgrade engine version"))
        if not versions:
            dialogs.information(parent, title,
                                tr("Install a newer hotfix in the Installs page first.") if kind == "hotfix"
                                else tr("Install a newer engine version in the Installs page first."))
            return
        choices = ForgeComboBox()
        choices.setMinimumHeight(36)
        for version in versions:
            label = display_release(version)
            if hotfix_number(version) > 1:
                label = tr("{version} · Hotfix {number}", version=label, number=hotfix_number(version))
            choices.addItem(label, version)
        dialog = dialogs.HubDialog(
            parent, title=title,
            text=tr("This deletes the project's old runtime and installs the selected engine and Python runtime. "
                    "Project assets and settings are preserved. Changes made inside the old runtime are removed."),
            subject=(record.name, tr("Current engine: {version}", version=current)), content=choices,
        )
        dialog.addButton(tr("Cancel"), "reject")
        apply = dialog.addButton(tr("Reinstall runtime") if kind == "reinstall" else
                                 tr("Apply hotfix") if kind == "hotfix" else tr("Upgrade engine"), "accept")
        dialog.setDefaultButton(apply)
        dialog.exec()
        if dialog.clickedButton() is not apply:
            return
        progress = CustomProgressDialog(parent, title=title, steps=(
            ("Private Python runtime", ("Removing previous project runtime", "Creating project", "Copying", "Extracting")),
            ("Engine files", ("Checking the project runtime", "Installing Infernux", "Validating project runtime")),
            ("Editor settings", ("Writing project editor settings",)),
        ))
        self._start_creation(InitProjectWorker(self.model, record.name, record.path, choices.currentData(),
                                             project_id=project_id), progress)

    def create_project(self, parent):
        from view.new_project_view import NewProjectView

        if self._creation_dialog is not None:
            self._creation_dialog.show()
            self._creation_dialog.raise_()
            return

        dialog = NewProjectView(self.version_manager, self.runtime_manager, parent)
        self._creation_dialog = dialog
        try:
            accepted = dialog.exec() == QDialog.Accepted
        finally:
            self._creation_dialog = None
        if not accepted:
            return

        new_name, project_path, engine_version = dialog.get_data()
        if not new_name:
            dialogs.warning(parent, tr("Missing Name"), tr("Please enter a project name."))
            return
        if not project_path:
            dialogs.warning(parent, tr("Missing Location"), tr("Please choose a project location."))
            return
        if self.launch_context.uses_installed_versions and not engine_version:
            dialogs.warning(parent, tr("Missing Version"), tr("Please select an installed engine version."))
            return
        progress_dialog = CustomProgressDialog(parent)
        self._start_creation(InitProjectWorker(self.model, new_name, project_path, engine_version), progress_dialog)

    def _start_creation(self, worker, progress_dialog):
        self._creation_dialog = progress_dialog
        progress_dialog.show()
        self._creation_thread = QThread(self)
        self._creation_worker = worker
        self._creation_worker.moveToThread(self._creation_thread)

        self._creation_thread.started.connect(self._creation_worker.run)
        self._creation_worker.progress.connect(progress_dialog.set_status)
        # quit() is thread-safe. It must not depend on the GUI event loop,
        # which is already stopping when aboutToQuit waits for initialization.
        self._creation_worker.finished.connect(self._creation_thread.quit, Qt.DirectConnection)
        self._creation_worker.error.connect(self._creation_thread.quit, Qt.DirectConnection)
        self._creation_thread.finished.connect(self._creation_worker.deleteLater)
        self._creation_thread.finished.connect(self._finish_creation)
        QApplication.instance().aboutToQuit.connect(self._wait_for_creation)
        self._creation_thread.start()

    @Slot()
    def _wait_for_creation(self):
        if self._creation_thread is not None:
            self._creation_thread.wait()
            self._finish_creation(show_dialogs=False)

    @Slot()
    def _finish_creation(self, *, show_dialogs=True):
        if self._creation_thread is None:
            return
        thread, worker, progress = self._creation_thread, self._creation_worker, self._creation_dialog
        thread.wait()
        try:
            record = None
            if worker.error_message:
                if show_dialogs:
                    summary, _, rest = worker.error_message.partition("\n")
                    dialogs.critical(
                        progress, tr("Runtime installation failed") if worker.project_id else tr("Project Creation Failed"), summary,
                        detail=worker.error_message if rest.strip() else "",
                        kicker=tr("CREATION SEQUENCE ABORTED"),
                    )
            elif worker.project_id:
                record = self.model.db.get_project(worker.project_id)
            elif worker.project_dir:
                record = self.model.add_project(worker.name, worker.project_dir)
                if record is None and show_dialogs:
                    dialogs.warning(
                        progress, tr("Project Created"),
                        "The project was created successfully, but it is already registered in Hub.\n\n"
                        f"{worker.project_dir}",
                    )
            self.project_list.refresh()
            if record is not None:
                self.project_list.select_project(record.project_id)
                if show_dialogs:
                    toast(self.project_list, tr("Project engine updated") if worker.project_id else
                          tr("{name} is ready. Press Enter to launch.", name=worker.name))
        finally:
            QApplication.instance().aboutToQuit.disconnect(self._wait_for_creation)
            progress.finish()
            progress.deleteLater()
            thread.deleteLater()
            self._creation_thread = self._creation_worker = self._creation_dialog = None
