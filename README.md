<p align="center">
  <a href="https://infernux-engine.com/"><img src="docs/assets/logo.svg" width="96" alt="Infernux logo"></a>
</p>

**0.4.8** adds native CPU and Vulkan training and inference, model checkpoints, and engine interfaces that connect neural computation to rendering and physics. See the [changelog](UpdateLog.md).

<h1 align="center">Infernux · 熔炉</h1>

<p align="center">
  <strong>Build worlds. Give them intelligence.</strong><br>
  An open-source game engine you write in Python, on its way to 3N: a <b>Neural Network-Native</b> engine.
</p>

<p align="center">
  <a href="https://github.com/ChenlizheMe/Infernux/releases"><img src="https://img.shields.io/badge/version-0.4.8-orange.svg" alt="Infernux 0.4.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.13-3776AB.svg" alt="Python 3.13">
  <img src="https://img.shields.io/badge/graphics-Vulkan%20%C2%B7%20WebGPU-c8444b.svg" alt="Vulkan and WebGPU">
  <a href="https://github.com/ChenlizheMe/Infernux/actions/workflows/ci.yml"><img src="https://github.com/ChenlizheMe/Infernux/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<p align="center">
  <a href="https://infernux-engine.com/">Website</a> ·
  <a href="https://infernux-engine.com/download.html">Download</a> ·
  <a href="https://infernux-engine.com/start.html">Get started</a> ·
  <a href="https://infernux-engine.com/wiki/site/en/api/index.html">API</a> ·
  <a href="https://infernux-engine.com/roadmap.html">Roadmap</a> ·
  <a href="https://infernux-engine.discourse.group/">Community</a> ·
  <a href="README-zh.md">简体中文</a>
</p>

## What is Infernux?

Infernux is an open-source game engine with **Python scripting** and a **C++ runtime**. Write gameplay, editor tools, render pipelines and numerical kernels in Python. Native Players use Vulkan and the Web Player uses WebGPU.

Our goal is a **3N (Neural Network-Native) engine**. A model can read the same world state as gameplay code, choose actions and run in parallel simulated worlds. See [the roadmap](https://infernux-engine.com/roadmap.html#tree-neural) for deployment plans.

```python
import infernux as inx


class Spin(inx.InxComponent):
    speed: float = inx.serialized_field(default=90.0, range=(0.0, 360.0))

    def update(self, delta_time: float) -> None:
        self.transform.rotate(inx.Vector3(0.0, self.speed * delta_time, 0.0))
```

<sub>An ordinary Python class. `speed` appears in the Inspector and can be tuned while the game runs.</sub>

> [!WARNING]
> Infernux is **alpha software** under active development. APIs still change between releases, and while native CPU/Vulkan neural execution and parallel multi-world stepping have landed, full replay tooling and cross-target Player inference remain roadmap items. It is ready for experiments, tools and small games, not yet for a production schedule.

## Highlights

- **Python first.** Components with Inspector fields, coroutines and prefabs. Project scripts and plugins hot-reload transactionally, including the behaviour of instances that already exist.
- **A renderer you can author.** Describe a RenderStack in Python and the native RenderGraph runs it: Forward, Forward+ and Deferred paths, PBR, shadows, post-processing, GPU particle graphs, skinned animation, screen and world-space UI.
- **A complete game loop.** Multi-scene editing, FBX and Blender import with live source sync, Jolt rigid bodies and scene queries, audio, animation state machines and Timeline.
- **Compute in the game.** Batch NumPy access to world data, CPU/GPU JIT kernels, and native CPU/Vulkan neural execution for numerical gameplay. This is the data path models use.
- **An editor you can extend.** Dockable panels and menus written in Python. InxPackage plugins carry components, tools, assets and platform exporters. An optional MCP plugin lets agents drive the editor through the same command and undo paths you use.
- **Built to be inspected.** Assets keep a GUID identity from import to cooked Player. Players load a packed asset index, never your project folder.

## Platforms

| Target | Editor | Player | Graphics |
| --- | :---: | :---: | --- |
| Windows x64 | ✅ | ✅ | Vulkan |
| Linux x86_64 | ✅ | ✅ | Vulkan |
| Android arm64 / x86_64 | — | APK / AAB | Vulkan |
| Web | — | HTML + WASM | WebGPU |

Requirements and known limits per platform are in [SUPPORT.md](SUPPORT.md#platform-support).

## Get started

**Use the engine.** Install [InfernuxHub 0.4.8-3](https://infernux-engine.com/download.html), pick an engine version and create a project. The Hub manages Python environments and Android tools for you; no native compiler is needed. Then follow the [five-step start](https://infernux-engine.com/start.html) to a component spinning a cube, explore [component callbacks](https://infernux-engine.com/wiki/site/en/api/InxComponent.html), and browse the [API reference](https://infernux-engine.com/wiki/site/en/api/index.html).

Already have Hub? Open **Settings → Check for Updates**, then choose **Update and restart**. The full Hub version is shown in Settings; the sidebar only shows the base version. Before reinstalling, exit Hub from the system tray so an older background process does not reopen in place of the new version. Hub and engine versions are independent: use Hub **0.4.8-3** with engine **0.4.8**. [Hub release notes and direct installers](https://github.com/ChenlizheMe/Infernux/releases/tag/hub-v0.4.8-v3).

**Build from source.** Windows needs a Visual Studio installation with the
Desktop C++ workload, CMake 3.25+, the Vulkan SDK and Python 3.13. The Windows
preset lets CMake select the newest compatible Visual Studio generator installed
on the machine.

```powershell
git clone --recurse-submodules https://github.com/ChenlizheMe/Infernux.git
cd Infernux
./scripts/setup/configure_development.ps1
conda activate infernux
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
cmake --build --preset windows-msvc-install-wheel
python packaging/launcher.py
```

If configuration cannot create the selected generator, install a CMake version
that lists a compatible Visual Studio generator in `cmake --help`, or set
`CMAKE_GENERATOR` to one of the listed generators and configure again.

On Linux, run `scripts/setup/install_linux_dependencies.sh` and `bash scripts/setup/configure_development.sh`, activate `infernux`, then use the `linux-clang-release` and `linux-clang-install-wheel` presets. [CONTRIBUTING.md](CONTRIBUTING.md) covers the full workflow.

## The road to 3N

| Stage | Status | What it unlocks |
| --- | --- | --- |
| Python authoring, batch world APIs, CPU/GPU compute | ✅ Available | Models and gameplay share one data path into the world |
| Seeded fixed-step determinism, snapshots and replay | 🟡 In progress | Seeded fixed-step and reset determinism ship today; full replay runner is planned |
| Parallel multi-world stepping and articulated robot batches | ✅ Available | Concurrent CPU worlds and zero-glue rigid/hinge/contact batch exchange |
| Native CPU/Vulkan neural execution and portable Player inference | 🟡 In progress | Native CPU/Vulkan training and inference ship today; cross-target Player deployment is planned |

The [roadmap](https://infernux-engine.com/roadmap.html) tracks the main branch. It includes [ray-traced diffuse GI](https://infernux-engine.com/roadmap.html#node-rendering-5-6), [InxPhyGPU rigid bodies](https://infernux-engine.com/roadmap.html#node-physics-0-0) alongside Jolt, and [scene preloading](https://infernux-engine.com/roadmap.html#node-foundation-1-9). Check the [release notes](UpdateLog.md) for features available in each download.

## Community

- 💬 Questions, demos and ideas: [community forum](https://infernux-engine.discourse.group/)
- 🐛 Reproducible bugs: [GitHub issues](https://github.com/ChenlizheMe/Infernux/issues)
- 🧩 Plugins: [plugin template](https://github.com/InfernuxEngine/infernux_plugin_template)
- 🛠️ Contributing: start with [CONTRIBUTING.md](CONTRIBUTING.md)

## License

Infernux is released under the [MIT license](LICENSE): free to use, no royalties. Third-party notices are indexed in [licenses](licenses/README.md). [Code signing policy](licenses/signing/CODE_SIGNING_POLICY.md) for the official Windows Hub, installer and InfernuxPlayer.dll. Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

<details>
<summary>Citing Infernux</summary>

```bibtex
@software{chen2026infernux,
  author  = {Chen, Lizhe},
  title   = {Infernux},
  year    = {2026},
  version = {0.4.8},
  url     = {https://github.com/ChenlizheMe/Infernux}
}
```

</details>
