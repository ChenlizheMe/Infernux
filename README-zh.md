<p align="center">
  <a href="https://infernux-engine.com/"><img src="docs/assets/logo.svg" width="96" alt="熔炉标志"></a>
</p>

**0.4.8** 加入原生 CPU 与 Vulkan 训练和推理、模型检查点，以及连接神经计算与渲染、物理的引擎接口。详见[更新日志](UpdateLog-zh.md)。

<h1 align="center">熔炉 · Infernux</h1>

<p align="center">
  <strong>创造世界，让智能成为其中一部分。</strong><br>
  一款用 Python 创作的开源游戏引擎，正驶向 3N：<b>神经网络原生</b>引擎。
</p>

<p align="center">
  <a href="https://github.com/ChenlizheMe/Infernux/releases"><img src="https://img.shields.io/badge/version-0.4.8-orange.svg" alt="Infernux 0.4.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT 协议"></a>
  <img src="https://img.shields.io/badge/python-3.13-3776AB.svg" alt="Python 3.13">
  <img src="https://img.shields.io/badge/graphics-Vulkan%20%C2%B7%20WebGPU-c8444b.svg" alt="Vulkan 与 WebGPU">
  <a href="https://github.com/ChenlizheMe/Infernux/actions/workflows/ci.yml"><img src="https://github.com/ChenlizheMe/Infernux/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<p align="center">
  <a href="https://infernux-engine.com/">官网</a> ·
  <a href="https://infernux-engine.com/download.html">下载</a> ·
  <a href="https://infernux-engine.com/start.html">开始使用</a> ·
  <a href="https://infernux-engine.com/wiki/site/zh/api/index.html">API</a> ·
  <a href="https://infernux-engine.com/roadmap.html">路线图</a> ·
  <a href="https://infernux-engine.discourse.group/">社区</a> ·
  <a href="README.md">English</a>
</p>

## 熔炉是什么？

熔炉是一款使用 **Python 脚本**和 **C++ 运行时**的开源游戏引擎。你可以用 Python 编写玩法、编辑器工具、渲染管线与计算内核。原生 Player 使用 Vulkan，Web Player 使用 WebGPU。

我们的目标是构建 **3N（神经网络原生）引擎**。模型与玩法代码可以读取同一份世界状态，选择动作，在多个并行的模拟世界中运行。部署计划见[神经计算路线图](https://infernux-engine.com/roadmap.html#tree-neural)。

```python
import infernux as inx


class Spin(inx.InxComponent):
    speed: float = inx.serialized_field(default=90.0, range=(0.0, 360.0))

    def update(self, delta_time: float) -> None:
        self.transform.rotate(inx.Vector3(0.0, self.speed * delta_time, 0.0))
```

<sub>一个普通的 Python 类。`speed` 会出现在 Inspector 中，游戏运行时也能随时调整。</sub>

> [!WARNING]
> 熔炉仍是 **Alpha 阶段** 的软件，正在积极开发中。不同版本之间 API 仍会变化；虽然原生 CPU/Vulkan 神经网络执行与多世界并行步进已经落地，完整回放工具与跨目标 Player 推理仍在路线图中。它适合实验、工具开发和小型游戏，暂不适合有严格排期的商业项目。

## 亮点

- **Python 优先。** 带 Inspector 字段的组件、协程与 Prefab；项目脚本和插件支持事务式热重载，已经存在的实例也会随之更新行为。
- **可以编写的渲染器。** 用 Python 描述 RenderStack，由原生 RenderGraph 执行：Forward、Forward+ 与 Deferred 路径，PBR、阴影、后处理、GPU 粒子图、蒙皮动画，以及屏幕与世界空间 UI。
- **完整的游戏工作流。** 多场景编辑，FBX 与 Blender 导入并实时同步源文件，Jolt 刚体与场景查询，音频、动画状态机与 Timeline。
- **把计算带进游戏。** 用 NumPy 批量读写世界数据，结合 CPU/GPU JIT 内核与原生 CPU/Vulkan 神经网络执行支撑计算驱动的玩法，这正是模型接入世界的数据通道。
- **可以扩展的编辑器。** 用 Python 编写可停靠面板与菜单；InxPackage 插件可携带组件、工具、资源与平台导出器；可选的 MCP 插件让 Agent 通过与你相同的命令和撤销路径操作编辑器。
- **经得起检查。** 资源从导入到 Player 构建始终保有 GUID 身份；Player 读取打包后的资源索引，而不依赖你的项目目录。

## 平台

| 平台 | 编辑器 | Player | 图形后端 |
| --- | :---: | :---: | --- |
| Windows x64 | ✅ | ✅ | Vulkan |
| Linux x86_64 | ✅ | ✅ | Vulkan |
| Android arm64 / x86_64 | — | APK / AAB | Vulkan |
| Web | — | HTML + WASM | WebGPU |

各平台的要求与已知限制见 [SUPPORT.md](SUPPORT.md#platform-support)。

## 开始使用

**直接使用引擎。** 安装 [InfernuxHub 0.4.8-3](https://infernux-engine.com/download.html)，选择引擎版本并创建项目。Hub 会替你管理 Python 环境与 Android 工具，无需安装原生编译器。然后跟着 [五步入门](https://infernux-engine.com/start.html) 写出第一个让方块旋转的组件，再查看[组件生命周期回调](https://infernux-engine.com/wiki/site/zh/api/InxComponent.html) 或查阅 [API 参考](https://infernux-engine.com/wiki/site/zh/api/index.html)。

已有 Hub？打开 **设置 → 检查更新**，选择 **更新并重启**。请在设置里确认完整的 Hub 版本；左侧栏只显示基础版本号。重新安装前，请从系统托盘退出 Hub，避免后台旧进程被重新唤醒。Hub 与引擎分别更新：当前使用 Hub **0.4.8-3** 搭配引擎 **0.4.8**。[Hub 更新说明与直接安装包](https://github.com/ChenlizheMe/Infernux/releases/tag/hub-v0.4.8-v3)。

**从源码构建。** Windows 需要安装带 C++ 桌面开发工作负载的 Visual
Studio、CMake 3.25+、Vulkan SDK 与 Python 3.13。Windows 预设会让 CMake
自动选择本机安装的最高兼容 Visual Studio generator。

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

如果配置时无法创建所选 generator，请升级到 `cmake --help` 中列出该
generator 的 CMake，或设置 `CMAKE_GENERATOR` 为列表中的某一项后重新配置。

Linux 上先运行 `scripts/setup/install_linux_dependencies.sh` 与 `bash scripts/setup/configure_development.sh`，激活 `infernux` 环境，再使用 `linux-clang-release` 与 `linux-clang-install-wheel` 预设。完整流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 通往 3N 的航线

| 阶段 | 状态 | 带来的能力 |
| --- | --- | --- |
| Python 创作、批量世界 API、CPU/GPU 计算 | ✅ 已可用 | 模型与玩法共用同一条进入世界的数据通道 |
| 种子化定步确定性、快照与回放 | 🟡 进行中 | 种子化定步与重置确定性已交付；完整回放执行器规划中 |
| 多世界并行步进与关节机器人批处理 | ✅ 已可用 | CPU 多世界真正并发推进，刚体/铰链/足端接触批量直连 |
| 原生 CPU/Vulkan 神经执行与跨平台 Player 推理 | 🟡 进行中 | 原生 CPU/Vulkan 训练与推理已交付；全目标平台 Player 部署规划中 |

[路线图](https://infernux-engine.com/roadmap.html)跟踪主干进度，包括[光追漫反射间接光](https://infernux-engine.com/roadmap.html#node-rendering-5-6)、与 Jolt 并存的 [InxPhyGPU 刚体求解器](https://infernux-engine.com/roadmap.html#node-physics-0-0)和[场景预加载](https://infernux-engine.com/roadmap.html#node-foundation-1-9)。下载版已包含的功能请查阅对应版本的[更新日志](UpdateLog-zh.md)。

## 社区

- 💬 提问、展示与讨论：[社区论坛](https://infernux-engine.discourse.group/)
- 🐛 可复现的问题：[GitHub Issues](https://github.com/ChenlizheMe/Infernux/issues)
- 🧩 插件开发：[插件模板](https://github.com/InfernuxEngine/infernux_plugin_template)
- 🛠️ 参与贡献：从 [CONTRIBUTING.md](CONTRIBUTING.md) 开始

## 许可

熔炉以 [MIT 协议](LICENSE) 开源，永久免费，不抽成。第三方版权声明集中索引在 [licenses](licenses/README.md)。[代码签名政策](licenses/signing/CODE_SIGNING_POLICY-zh.md)适用于官方发行的 Windows 版 Hub、安装器和 InfernuxPlayer.dll。签名服务由 [SignPath.io](https://signpath.io/) 免费提供，证书由 [SignPath Foundation](https://signpath.org/) 颁发。

<details>
<summary>引用熔炉</summary>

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
