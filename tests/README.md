# Tests

Run commands from the repository root in `conda activate infernux` (Python 3.13).
See [CONTRIBUTING.md](../CONTRIBUTING.md) for build prerequisites.

## Native engine

Build the matching Editor and Player before testing. Use the Windows or Linux
CMake presets from `.github/workflows/ci.yml`; do not mix a source checkout with
an unrelated installed native module.

```sh
python -m pytest tests/python tests/isolated -q -ra
```

`tests/python` shares a native Editor/renderer.
`tests/isolated` gives each lifetime or crash scenario its own native process.
Both require the current native runtime. Missing native binaries are setup errors.

Run `python -m pytest tests/python/test_scene_skybox_dependencies.py -q` to
check the authored sky and opaque foreground on the first completed Game image.
The deferred tests also check the transparent monitor on a new image after its
camera writes. One test holds that camera on demand through the first readback
and verifies that the same pixels change from black to blue.

On a Windows desktop with room to the right of a 1090 × 765 editor window,
run `python -m tests.acceptance.editor_panel_drag`. The probe opens a disposable
workspace, clicks the Game speaker, drags the tab outside the main window,
checks the full-size native window before and after release, restores audio
there and docks it back beside Scene. Run `python -m pytest tests/python/test_audio_streaming.py -q`
to verify playback time, independent asset previews and mixer gain while muted.

Run `python -m pytest tests/isolated/test_player_background_programs.py tests/python/test_player_resident_scene_api.py -q`
to check that held Player loads continue warming physics pipelines without
repeating scene compilation, activating the scene or advancing simulation time.

Run `python -m pytest tests/python/test_inxpackage_plugins.py tests/isolated/test_editor_plugin_asset_errors.py -q`
to check package updates and rollback. The Windows test opens real readers
during removal, metadata publication and audio restoration. A separate test
checks that persistent errors retain blocked backups and allow unrelated
files to be restored.

Temporary authoring projects in shared tests should inject a physics settings
recipient or restore the previous solver configuration. The pendulum momentum
comparison fixes the Jolt baseline at 10 velocity steps and 4 position steps,
with one collision step per 20 ms tick for both backends.

Isolated simulation tests use `tests/isolated/runtime_play.py` to enter Play,
create probes inside the runtime world, and wait for each requested fixed step
to finish and publish. Run the contact mutation and body publication cases with

```sh
python -m pytest tests/isolated/test_physics_callback_lifetime.py tests/isolated/test_physics_broadphase_publication.py tests/isolated/test_physics_record_lifetime.py tests/isolated/test_physics_hierarchy_publication.py -q
```

The dock-close regression drives native pointer input against real docked panels
and the dirty-document modal, checking consecutive frames and file persistence
for Save, Discard, Cancel, and a clean close:

```sh
python -m pytest tests/isolated/test_unsaved_panel_close.py -q -ra
```

For installed-wheel validation, clear `PYTHONPATH` and
`INFERNUX_NATIVE_MODULE_DIR` and pass `-o pythonpath=`. On headless Linux, use
Xvfb and the Vulkan configuration from the desktop workflow.

Run `python -m pytest tests/python/test_render_effect_runtime.py -q` to check
live effect publication. The Bloom test preserves file length and modification
time across an edit and verifies that repeating an unchanged publication keeps
the same artifact revision.

Run `python -m pytest tests/python/test_temporal_aa_gpu.py -q` for thin gaps,
sky reprojection, soft shadows and distant slats. The thin-gap pan advances
one eighth of a pixel per accepted Game view. It captures 16 consecutive
views after eight steps and finishes their readbacks after the pan so that
GPU polling cannot insert stationary frames into the motion sequence.

The retained suites focus on scene and asset roundtrips, Play/Stop, script
publication, Undo/Redo, GUID ownership, native lifetimes, JIT execution, rendering,
audio and physics. Add a focused regression for a distinct failure; prefer
extending a real workflow over another default snapshot or mock-only matrix.
The current API and file formats are authoritative; historical migrations do not
need a parallel test suite.

`tests/python/test_editor_interaction_selection.py` checks that single- and
multi-object Transform edits, deselection and tab switches undo and redo
independently, including a pending edit committed by the click that clears selection.

Plugin startup source ownership and canonical-path reuse are checked without
an Editor window by `tests/isolated/test_startup_source_ownership.py`; source
retirement remains covered by `tests/isolated/test_script_domain_relocation.py`.

Scene read projection reuse is covered by the Foundation-only native
`infernux.scene_document_read_cache` case and the headless
`tests/isolated/test_scene_document_read_cache.py` workflow. They exercise file
revision changes, imported metadata, bounded retention, consumer ownership and
cooked VFS mount changes without creating an Editor window or graphics device.

For publication, recovery and batch correctness changes, these focused suites
cover finalized reload history collection and runtime imports, retryable editor
rollback, Scene-bound batch identity, and final world poses across hierarchies:

```sh
python -m pytest tests/python/test_candidate_import_transaction.py tests/python/test_play_mode_component_body_reload.py tests/python/test_editor_transactions.py tests/python/test_transform_batch_boundaries.py tests/python/test_inxpack_compression.py -q -ra
ctest --preset windows-msvc-release -R "inxpack|runtime_frame_barrier|ui_transform_dependencies" --output-on-failure
```

Use the matching `linux-clang-release` preset on Linux. The native cases also
check that staged world writes preserve the committed Transform serial until a
real change is published, and that extraction rejects output directory links,
replaces hard-linked outputs safely, and preserves old files on decode failure.

## Portable Hub

No compiled engine or Vulkan device is required:

```sh
python -m pip install pytest PySide6 packaging PyYAML numpy
python -m pytest tests/hub tests/contracts -q -ra
```

Set `QT_QPA_PLATFORM=offscreen` without a display. Linux Qt also requires its
system EGL/OpenGL libraries. These suites retain installation, runtime publication,
permissions, project launch, updater and release identity workflows. Tests use
disposable projects; cleanup tests require Git and PowerShell 7.

## GPU and Player acceptance

CTest runs native C++ tests. Hosted desktop CI also runs the software Vulkan gate
and the native Python suite; software drivers are test dependencies, not shipped
renderer fallbacks.

Hosted Windows and Linux jobs configure `-DINFERNUX_SOFTWARE_VULKAN_TESTS=ON`.
CPU rasterization gets twice the render time and an extra 30 seconds for
process startup and shutdown. This only affects Vulkan correctness tests.
Hardware runs use the original limits by default. Both paths require the same
rendered work, pixel checks and resource retirement.

For asynchronous rendering tests, use `SceneFrames` or `GameFrames` from
`tests/gpu/renderer_fixture.py`. A host callback can run without executing
a view, or present the same completed image several times. Call
`GameFrames.mark_changed()` after changing the inputs under test. It excludes
work accepted before the change, including frames still in flight. Declare
offscreen camera producers and meshes when the readback depends on their
writes or uploads. For rejected publications, check the rejection and the
last valid output explicitly. Keep a wall-clock deadline for stalled work.

Advance per-camera history on that camera's graph executions. When comparing
temporal images, match input history age even if a monitor reads the previous
write. Shared Python hosts use `run_render_frames` to detach post-draw callbacks
on exit. The native `infernux.camera_culling_isolation` test also exercises
recycling a frame that previously owned older material values and temporarily
borrowed another frame's geometry. The neutral host regression in
`infernux.rhi_render_host` cycles through the graphics slots and checks the
accepted ticket, completion receipt and lifetime of the submitted resources.
It also pauses at both integration and publication, changes a live camera
and recaptures the view plans. The paused display must retain the last
completed camera and UI without publishing the unfinished physics step.
`infernux.presentation_sequence_gpu` checks the visible change from blue to
red during Pause, stationary physics and normal progress after Resume.

`infernux.gpu_upload` services previews on every owner callback but counts
only Scene graph executions toward its 240-frame bound. It checks the bound
texture's resident GPU version before switching the material and waits for
the hot-reloaded version before forcing eviction. A separate wall-clock
deadline catches a renderer that never executes the graph.

`infernux.scene_residency_soak` checks 50 unload cycles after warming the
change journal. Each cycle waits for the Scene render graph to execute after
activation and before Play, with actual draws and the mesh and texture queues
drained. The fixture has no Game camera and owner callbacks
can run even when the GPU cannot record a frame. Stop must unpublish the Play
Worlds immediately. The fixture waits for their deferred disposal before
unloading the authoring scene, collects cyclic proxies once per unload, then
checks `gpu_residency_snapshot["empty_world_drain_pending"]` and outstanding
material descriptors before sampling memory. A drain must still be pending
while any descriptors retire. Empty-world cleanup releases completed Vulkan
command pool storage, including the old high-water allocations in inactive
slices. Each drain has a five-second limit. CTest allows 90 seconds on hardware or 210 seconds on software Vulkan.

`infernux.render_graph_compute_indirect` attempts a second particle submission
before recording the first burst after reset. The scheduler must preserve the
burst until execution or an explicit reset. `test_particle_active_views.py`
checks the resulting particle counts and rendered pixels across restart.

`test_m0_filesystem_and_echo_ring.py` exercises duplicate save notifications
and external rewrites. On Linux it also forces identical file revisions after
a real rewrite to check both the native history query and Python ledger.

`infernux.material_document` also counts outstanding allocations during runtime
material churn without a shader reload. This catches expired registry entries
that retain shared allocation storage after the material destructor runs.
The check also verifies that the surviving material is still discoverable once.

The Windows gate builds a pinned SwiftShader with patches in
`scripts/setup/patches/`. The optimizer patch keeps the shadow sampling loops
intact. The resolve patch limits dynamic MSAA resolves to the render area.
The compute patch bounds the shader control-flow queue, preserves scalar
atomics for each active lane and uses a higher-order sine approximation for
non-relaxed operations. Check rotation accuracy in `test_shader_library_geometry.py`.
When updating this driver, check the partial
resolve readback in `infernux.render_graph_queue_replay`, the packaged Windows
Player smoke test, GPU continuous collision tests and the mixed-precision
and indexed-loss cases in `tests/python/test_nn_static_operators.py`.

The GPU CCD chain in `test_integration_physics.py` checks momentum transfer from a
single continuous source through initially discrete bodies, including a chain of
72 balls. Run `TestContinuousCollisionDetection` on software Vulkan as well as
hardware when changing how sweep sources or candidates are enumerated.

The mesh domain audits check that an incompatible material shows the error
surface on first use and retains its last valid rendering after an edit.
The deformation audits compare all 15 combinations of pipeline, sample count
and scale. Allow time for cold CPU shader compilation in those tests.

The surface-discard suite compares authored clip coverage with a half-quad
geometry reference in Forward, Forward+, Deferred and a separate depth pass.
It checks the receiver shadow and toggles the material alpha threshold independently.

Surface-discard failures retain floating-point `images.npz`, RGB PNG previews,
and `evidence.json` (coverage metrics, frame/pass information and logs). Set
`INFERNUX_SURFACE_DISCARD_EVIDENCE` to a persistent output directory before
running `tests/python/test_surface_discard_coverage.py`; otherwise evidence is
written under that test's `tmp_path`. Desktop CI uploads the persistent failure
directory even when pytest fails. Captures are kept in memory before assertions
and exported on failure, before asset cleanup; abrupt process termination cannot
export these images. PNG previews are clamped to [0, 1], without tone mapping;
numerical comparisons always use the original floating-point data.

The runtime-neutral evidence contracts run without a native engine:

```sh
python -m pytest tests/contracts/test_surface_discard_diagnostics.py -q
```

```sh
python tests/gpu/run.py --list
```

Use `.github/workflows/platform-player.yml` for Windows, Linux, Android and Web
Player build and runtime commands. Work on a copy of
`tests/fixtures/multiplatform_player` under `out/`. Its acceptance harnesses verify
startup, input, rendered output and shutdown. Hardware audio/device acceptance
remains separate from software-driver tests.

For live Web Player checks, `web_mobile_input_smoke.cjs` requests the next game
image from the Player capture queue during presentation. Inspect
`canvasReadbacks[].presentedFrame` alongside the independent Chromium compositor
sample. A paused capture reads the requested frame directly because the game
will not submit another frame.

Keep scene binding translation units under `cpp/bindings/python/BindingScene*.cpp`.
The Web runtime selects that group separately from the desktop binding manifest.
After renaming a source, run `python cmake/check_source_manifest.py` and verify
the Web runtime link in the platform workflow.

The fixture click must publish a new diagnostic after the tap. Run
`node --test tests/acceptance/web_canvas_capture_contract.test.cjs` to verify
that stale messages cannot pass the check and a fresh message is observable
even if the browser schedules no further animation frames.

Inspect pytest's `-ra` output: an unavailable platform, tool or device is not a
successful validation. Keep reports and temporary probes under ignored `out/` or
`dev/`, not alongside authored engine resources.
