# RHI 后端架构

状态：050 分支 RHI 层已落地（Web/Vulkan 共用同一 RHI 契约、中立 host 与
`PlayerRenderRuntime`）；生产 host 的帧循环迁移是后续渲染宿主工作，见 §4.1。
实现以代码为准，本文只记录契约与边界。

## 0. 进度

已完成：

- `rhi::Backend` 契约与 `CreateBackend()` 工厂；桌面 Vulkan 实现
  `vk/runtime/EngineVulkanBackend.cpp`。
- `RhiBackend.h` 不再包含编辑器 host 头：`RendererBackendHost` 只前置声明，
  `CreateEditorRenderHost` 默认实现放到 `RhiBackend.cpp`。RHI 头只暴露中性
  设备/提交/图/host 契约。
- 编辑器 host 接口从 `rhi/RhiBackendHost.h` 移到
  `renderer/host/RendererBackendHost.h`；`renderer/rhi/` 现在只放设备、提交、
  图和资源契约，`RendererBackendHost` 与 `NeutralRenderHost` 同属 host 层。
- 引擎核心不再包含或构造 Vulkan 后端类型；`check_rhi_boundary.py` 对
  `cpp/infernux/*` 强制 0 Vulkan 引用。
- 图形与 headless 两条路径的 instance/surface/device/queue 都由
  `Backend::Initialize` / `Backend::InitializeCompute` 创建；渲染 host 只准备
  swapchain 与渲染资源。
- `InxView` 头文件不再包含 Vulkan 类型；窗口只暴露不透明句柄和
  surface extent 通知。
- Vulkan 窗口实例扩展的枚举与 X11/Wayland 平台校验移入
  `vk/VulkanWindowExtensions.h`，由 Vulkan 后端在 `Backend::Initialize` 内完成；
  `BackendInit` 不再携带图形 API 专属字段。
- `check_rhi_boundary.py` 对 `cpp/infernux/platform/` 也强制 0 Vulkan 引用，
  平台层保持 API 中立。
- 中立 `rhi::RenderHost` 已定义；桌面 `RendererBackendHost` 继承它并实现
  device/lifecycle/presentation 契约；`Backend::CreateRenderHost` 返回中性
  `RenderHost`，`CreateEditorRenderHost` 作为编辑器过渡入口。
- `NeutralRenderHost` 已落地：持有 `RhiSceneRenderer`，接受引擎资产系统注入的
  纹理上传/解析回调；`Backend::WaitIdle` 补齐设备级等待。
- 新增原生契约测试 `infernux.rhi_render_host`：通过 `rhi::CreateBackend` 创建
  Vulkan 后端、初始化窗口/设备、请求中性 host，并用设备句柄构造的上传回调
  初始化共享场景渲染器；CTest 通过。
- `rhi::RenderHost` 增加离屏目标创建契约；`NeutralRenderHost` 在 backend
  device 上创建 `RenderTexture`，契约测试同时校验 attachment 有效。
- `NeutralRenderHost::SubmitCompute` / `WaitCompute` 通过 backend 的
  `ComputeHost` 提交中立计算录制；契约测试提交一次空录制并等待完成，验证
  host 已接入 backend 的提交路径。
- `rhi::Backend` 增加中立 `SubmitGraphics` 契约；Vulkan 后端新增
  `VulkanGraphicsQueue`（按 frame slot 的命令池/围栏异步提交，ticket 走
  `VulkanQueueManager` 时间线，`WaitSubmission` 显式等待）；Web 后端把同一
  录制适配到 `WebGpuComputeQueue::SubmitGraphics`。契约测试提交空图形录制、
  `WaitSubmission` 后校验完成状态。
- `NeutralRenderHost::ExecuteGraph` 打通第一条端到端的 RHI 帧路径：
  `RenderGraphDescription` → `RhiRenderGraph::Apply` → 资源初始化录制 →
  `RhiRenderGraph::Record` → `Backend::SubmitGraphics` → 完成票据。契约测试
  用 clear-only 图实际执行并校验完成。
- `NeutralRenderHost::ExecuteFrame` 支持多视图：每个 view 保持独立的
  `RhiRenderGraph`/depth program cache；编译后的 `RenderViewAccess`（reads/
  writes）交给共享 `RenderViewSchedule` 排序后合并到一次图形提交；
  `ExecuteFrame` 返回前不等待，`WaitFrame()` 通过
  `Backend::WaitSubmission` 等待该帧 ticket。契约测试覆盖 producer/consumer
  倒置、双视图执行、异步提交/等待，并校验 `LastViewOrder()`。
- `NeutralRenderHost::ExecuteSceneView` 把已捕获的 `RenderViewPlan` 交给共享
  `RhiSceneRenderer` 执行 `Prepare → BeginRecording → Record`，通过中立
  `SubmitGraphics` 异步提交；空 lighting 的 publication 在 host 边界直接拒绝。
  真实 RuntimeWorld 的端到端验证需 Player/Web host 接入后进行。
- `rhi::Presentation` 契约 + Vulkan 实现：swapchain 创建、extent/format、
  `Resize`、`Present`（acquire image → barrier → `vkCmdCopyImage` →
  renderFinished → present）。`Present` 约定源 `RenderTexture` 处于
  shader-read 布局，即 render graph 的输出布局；契约测试清空 screen target 后
  实际 present 成功。
- 新增 `PlayerRenderRuntime`：桌面 Player 与 Web host 的共享帧入口。它通过
  `CaptureRenderWorldViews` 捕获视图，逐个调用 `NeutralRenderHost::ExecuteSceneView`，
  `WaitFrame` 等待本帧全部 scene view ticket；`Present` 调用统一
  `rhi::Presentation`。screen composition/UI/particles 尚未并入该入口。
- `NeutralRenderHost::Composite`：host 持有中立 `FullscreenRenderer`，用调用方
  准备的全屏 pipeline/parameters 把 source 合成到 screen target；录制走中立
  `SubmitGraphics`，ticket 与其它帧提交一起由 `WaitFrame` 等待。
- `PlayerRenderRuntime` 增加 screen composition 准备：
  `PrepareScreenComposition(program, targetFormat)` 用
  `FullscreenPipelineCache` 生成 blit/display-encode pipeline，
  `ComposeScreen(source)` 调 `NeutralRenderHost::Composite`。视图捕获改为
  host 注入的 `CaptureCallback`，runtime 不直接依赖某个 RenderPipeline 实现。
- `NeutralRenderHost` 增加可选 `RhiScreenUIRenderer`：`ExecuteSceneView` 会在
  `Prepare` 后调用 `PrepareViewPipelines`，录制时处理 `DrawScreenUI` /
  `DrawWorldUI`，与 scene 使用同一帧提交。UI renderer 由 Player runtime/宿主
  持有，host 只借用。
- `NeutralRenderHost::UploadTexture` 实现中立的 CPU→GPU 纹理上传：创建
  RHI texture/view/sampler、upload buffer，用 `CommandEncoder` 的 transfer
  命令 + 布局屏障完成拷贝，再通过 `Backend::SubmitGraphics` 提交并等待。
  `InitializeSceneRenderer` 在调用方不提供 upload 回调时默认使用它；契约测试
  用空 callbacks 初始化共享场景渲染器，并直接上传一个 2 mip 的 RGBA8 纹理，
  校验 `TextureResource` 的 texture/view 句柄有效。
- `PlayerRenderRuntime::EnsureScreenTarget` 用 `PresentationInfo`（extent/format）
  创建 screen target；契约测试改为由 runtime 创建目标并通过 runtime present。
- `PlayerRenderRuntime::InitializeScreenUI` 用 host 的 `RhiSceneRenderer` 初始化
  共享 `RhiScreenUIRenderer` 并挂到 host；`SubmitFrame` 每帧调用
  `BeginFrame`，scene/UI 同批提交。契约测试覆盖初始化。
- `PlayerRenderRuntime::Initialize(callbacks)` 统一完成共享 scene renderer
  （host 尚未初始化时）与 screen UI renderer 的初始化；host 启动只需调用一次。
  契约测试用空 callbacks 走该入口。
- 真实 RuntimeWorld 端到端已在契约测试打通：创建 Scene + Camera、发布
  runtime world、`CapturePreview` 得到 `RenderWorldFrame`，构造
  `RenderViewPlan` 后 `PlayerRenderRuntime::SubmitFrame` 执行共享
  `RhiSceneRenderer`（scene 录制），再 `ComposeScreen` 到 screen target 并
  `Present`。这验证了 Vulkan RHI 上的完整中立帧路径（不含 ray/particles）。
- `NeutralRenderHost::SetSceneRecordHook` 允许宿主在共享 scene 录制之后追加
  authored 命令（ray page、particles、自定义 UI）；契约测试用真实 scene view
  验证 hook 被调用。Web host 迁移时可保留 ray/particle 特例。
- `PlayerRenderRuntime::SubmitFrame` 在 scene 完成后自动
  `ComposeScreen(sceneTarget → screenTarget)`；契约测试在准备 composition
  pipeline 后直接 `SubmitFrame` + `Present`，走完整自动路径。
- `CaptureRenderWorldViews` 的实现移入 `RenderViewCapture.h`（inline），
  `PlayerRenderRuntime::CaptureFrame` 可直接调用共享捕获契约；Web target 不再
  单独编译 `RenderViewCapture.cpp`。
- `NeutralRenderHost` 的 fullscreen host 现在通过 `LoadFullscreenProgram` 按设备
  shader 语言加载内置全屏程序；`PlayerRenderRuntime::CaptureFrame(publication,
  previous, pipeline)` 使用共享 `RhiSceneRenderer::CaptureViews` 与独立
  fullscreen pipeline cache，无需宿主再传 capture services。
- `PlayerRenderRuntime::RunFrame(publication, previous, pipeline)` 提供单调用帧入口：
  capture → scene/UI 执行 → 自动 composition → present；契约测试以一次
  `RunFrame` 完成真实 RuntimeWorld 的完整帧。
- 契约测试已走生产发布路径：
  `SceneRenderBridge::PublishRuntimeFrame`（共享 `CaptureFrame` + runtime world）→
  `AcquireLatestDisplayPublication` → `PlayerRenderRuntime::RunFrame`，验证
  bridge 发布、view plans、自动 composition 与 present 串通。宿主迁移只需把
  `PublishRuntimeFrame` 的 capture 委托给 runtime，再消费 display publication。
- `PlayerRenderRuntime::Resize` 现在显式重建 screen/scene target；契约测试在
  present 后 resize 并再次 `RunFrame`，验证 target 尺寸跟随 presentation、
  新尺寸下 capture/execute/compose/present 仍成立。
- `PlayerRenderRuntime::RunPublishedFrame(worldId, pipeline)` 直接从
  `SceneRenderBridge` 取最新 display publication 并跑完整帧；契约测试用它在
  bridge 发布后连续跑帧（含 resize 后），生产 host 迁移只差这一调用。
- `PlayerRenderRuntime` 只保留一个 `CaptureFrame(publication, previous,
  pipeline)` 入口，capture services 全部由共享 scene renderer 提供；宿主不再
  需要构造 `RenderViewCaptureServices`。
- `PlayerRenderRuntime` 增加 scene target 与 resize：`EnsureSceneTarget`、
  `Resize` 用 `PresentationInfo` 同步重建 screen/scene target；
  `SubmitFrame` 在没有 view 自身输出时优先写 scene target，并在已准备
  composition pipeline 时自动 `ComposeScreen(sceneTarget)`。
- Web 构建已加入 `NeutralRenderHost.cpp` 与 `PlayerRenderRuntime.cpp`；
  两者用 MSVC + Dawn/engine include 路径编译通过，确认 Web target 可以编译
  同一 host/runtime 源。Web host 尚未调用它们。
- `PlayerRenderRuntime::SubmitFrame` 的 capture 回调即使没有 view 也返回成功；
  `WaitFrame` 在没有待等待 ticket 时为 true，空帧不再被当成失败。契约测试
  注入 capture 回调验证空 publication 路径。
- screen composition 端到端验证：测试编译一个 fullscreen shader，
  `PrepareScreenComposition` 创建 pipeline，`ComposeScreen(source, {})`
  写入 screen target，`WaitFrame` 后 `Present` 上屏成功。`ComposeScreen`
  另有取 `RhiSceneRenderer::FullscreenView()` 的默认重载。
- Web 侧新增 `web/WebGpuPresentation.cpp`：实现同一 `rhi::Presentation`，
  从平台 canvas surface 取当前纹理并把合成好的 `RenderTexture` 拷贝上去；
  `BackendInit` 增加 `nativeSurface`/`presentationWidth`/`presentationHeight`/
  `presentationFormat`，Web Player 启动时把 `g_surface` 与当前 canvas 尺寸
  交给 backend。两个 Web 文件已用 MSVC + Dawn 头编译；浏览器实机待验证。
- Web 侧新增 `web/WebGpuBackend.cpp`：实现同一 `rhi::Backend`（device、
  compute host、`SubmitGraphics`、render host 工厂）并在 Web 构建中定义
  `rhi::CreateBackend()`。`BackendInit` 增加平台自建设备句柄
  `nativeDevice`；Web `main.cpp` 启动时创建 `g_backend` 并调用 `Initialize`，
  失败只记录 `INFERNUX_WEB_BACKEND_UNAVAILABLE`，暂不阻断既有 Web 路径。
  `SubmitRayTexturePages` 已优先走 `g_backend->SubmitGraphics`，不可用时回退
  旧的 `g_computeQueue` 路径；`SubmitGraphics` 同时保留 retained/receipt
  参数，与 Web 队列语义一致。该文件已用 MSVC + Dawn 头做编译检查；
  浏览器实机验证待做。

RHI 层已完成的部分：

1. `rhi::RenderHost` 与 `NeutralRenderHost` 已落地（第 4.1 节）。
2. `WebGpuBackend` 实现同一 `rhi::Backend` 契约（第 4.2 节）。
3. 中立 `PlayerRenderRuntime` 已通过真实 RuntimeWorld 的生产发布路径契约测试。
4. `SetSceneRecordHook` 为 ray/particle/自定义 UI 保留追加录制点。

剩余是生产 host 的渲染循环迁移（桌面 Player 与 Web `Frame()`），不属于 RHI
契约本身；见 §4.1。迁移完成后才能删除 Vulkan 专用 Player 场景路径。


## 1. 目标

引擎核心只认识 RHI 类型：

- 设备、队列、能力、提交、常驻统计由 `rhi::Backend` 拥有。
- 渲染器 host 由 `rhi::Backend::CreateRenderHost` 创建。
- 引擎源码不包含后端头文件，不出现 `VK_*`、`vk::`、`wgpu::` 或后端宏分支。
- 后端选择是构建/链接决定，不是运行期 `#ifdef`：桌面链接 Vulkan 后端模块，
  Web Player 链接 WebGPU 后端模块，Android 链接 Vulkan 后端模块。

非目标（本阶段不做）：

- 不追求“同一个渲染器实现直接跑在两种设备 API 上”。设备 API 差异保留在
  各自的 `Backend` 实现内。
- 不在引擎核心添加任何 `renderer/vk/` 或 `webgpu/` 的 include。

## 2. 分层

```
engine core (no backend headers)
  Infernux
    └── RenderRuntime            (engine-side frame orchestration)
          └── rhi::RenderHost    (device-level renderer host interface)
                ├── VulkanRenderHost   (desktop; wraps the Vulkan scene renderer)
                └── NeutralRenderHost  (future; WebGPU first, then desktop)
  rhi::Backend                    (device + compute + host factory)
        ├── EngineVulkanBackend   (desktop, vk/runtime/EngineVulkanBackend.cpp)
        └── WebGpuBackend         (Web Player plugin)
  platform host (SDL / Emscripten / Android): window, input, file system, assets
```

边界规则：

1. `cpp/infernux/function/renderer/rhi/` 只放设备/提交/图执行契约，不放后端实现。
2. `cpp/infernux/function/renderer/vk/` 可以出现 Vulkan 类型；`cmake/check_rhi_boundary.py`
   对 `vk/` 之外的地方保持 0 Vulkan 引用。
3. 后端实现放在后端目录，文件名直接说明角色（`EngineVulkanBackend.cpp`），
   不在引擎文件里写 `#if defined(INFERNUX_VULKAN)`。
4. `Infernux` 只保存 `std::unique_ptr<rhi::Backend>`；其它引擎 TU 通过
   `RhiBackend.h` 访问设备/计算服务，不直接接触具体后端类型。

过渡说明：`InxVkCoreModular` / `SceneRenderGraph` 目前仍编译在
`InfernuxRuntime` 中，因此 `EngineVulkanBackend.cpp` 也随 Runtime 编译。等
Vulkan 渲染 host 迁到独立后端模块后，这个文件随之迁移；在那之前它已经位于
`vk/runtime/`，不会把 Vulkan 头文件带回引擎核心。

## 3. 已落地的契约

### 3.1 `rhi::Backend`

```cpp
namespace infernux::rhi
{
struct ComputeBackendInit
{
    std::string pipelineCacheDirectory;
};

struct BackendInit
{
    void *nativeWindow = nullptr;
    std::string applicationName = "Infernux App";
    std::string engineName = "Infernux";
    std::string pipelineCacheDirectory;
    uint32_t framesInFlight = 2;
};

class Backend : public BackendContext
{
  public:
    [[nodiscard]] virtual bool Initialize(const BackendInit &init) = 0;
    [[nodiscard]] virtual bool RecreateSurface(void *nativeWindow) = 0;
    virtual void ReleaseSurface() = 0;
    [[nodiscard]] virtual Device &GetDevice() = 0;
    [[nodiscard]] virtual std::unique_ptr<RenderHost> CreateRenderHost(int framesInFlight) = 0;
    [[nodiscard]] virtual std::unique_ptr<RendererBackendHost> CreateEditorRenderHost(int framesInFlight);
    [[nodiscard]] virtual bool InitializeCompute(const ComputeBackendInit &init) = 0;
    virtual void WaitIdle() = 0;
    using GraphicsRecorder = std::function<void(const CommandEncoder &)>;
    [[nodiscard]] virtual SubmissionTicket SubmitGraphics(const GraphicsRecorder &record) = 0;
    virtual void ReleasePresentation() = 0;
};

[[nodiscard]] std::unique_ptr<Backend> CreateBackend();
}
```

- `CreateBackend()` 在桌面由 `vk/runtime/EngineVulkanBackend.cpp` 定义，在
  Web Player 由 WebGPU 插件定义；引擎核心只调用这个符号。
- `Backend::Initialize(BackendInit)` 拥有图形路径的 instance、surface、device
  和 queue 创建；`InitializeCompute` 供 headless GPU 使用；二者共用同一套设备
  生命周期。
- `RecreateSurface` / `ReleaseSurface` 由后端负责平台 surface 的替换与释放，
  渲染 host 只负责 swapchain 与 presentation 资源。
- 校验开关、队列策略等后端专属配置留在后端实现内，不进入中性契约。

### 3.2 引擎侧

- `Infernux::m_gpuServices` 是 `std::unique_ptr<rhi::Backend>`。
- `Infernux::CreateRenderer` 调用 `rhi::CreateBackend()`，再构造
  `InxRenderer`；`InxRenderer` 通过 `Backend::CreateRenderHost` 得到渲染器 host。
- `InxRenderer::Init` 在平台窗口创建后调用 `Backend::Initialize`，只传入窗口
  句柄、应用/引擎名、pipeline cache 目录与 frame-slot 数；后端自行解析所需的
  图形实例扩展，然后让渲染 host 只准备 presentation 与渲染资源。
- `Infernux::InitHeadless(gpu=true)` 通过 `Backend::InitializeCompute` 创建
  无 surface 的设备。
- `InxView` 只暴露不透明窗口句柄和 `RefreshSurfaceExtent()`；Vulkan 类型与
  Vulkan 扩展 API 不再出现在窗口层。

## 4. 剩余工作

### 4.1 中立 `rhi::RenderHost`（接口已落地，实现待迁移）

`rhi/RhiRenderHost.h` 定义了 Player 需要的最小 host 契约：

```cpp
class RenderHost
{
  public:
    virtual ~RenderHost() = default;
    [[nodiscard]] virtual Device &GetRhiDevice() = 0;
    [[nodiscard]] virtual const Device &GetRhiDevice() const = 0;
    [[nodiscard]] virtual bool IsInitialized() const noexcept = 0;
    virtual void WaitIdle() = 0;
    virtual void SetWindowSize(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual bool RefreshPresentationSize() = 0;
    virtual void SuspendPresentation() = 0;
    [[nodiscard]] virtual std::shared_ptr<RenderTexture> CreateRenderTexture(const RenderTextureDesc &);
};
```

桌面 `RendererBackendHost` 已继承它；`Backend` 的 host 创建分成两条明确路径：

- `CreateRenderHost`：返回 `std::unique_ptr<RenderHost>`，Player 使用；
- `CreateEditorRenderHost`：返回 `std::unique_ptr<RendererBackendHost>`，桌面编辑器
  过渡使用，其它后端可返回 `nullptr`。

剩余工作：

1. `PlayerRenderRuntime` 已具备完整帧入口
   `RunFrame → CaptureFrame → SubmitFrame（自动 composition）→ Present`，
   并有真实 RuntimeWorld 的契约测试；剩余是把它接到生产 host。
2. 桌面 Player 与 Web host 目前仍各自维护帧循环与场景录制：
   - 桌面 `InxRenderer` 仍用 `SceneRenderGraph` / `InxVkCoreModular` 渲染
     Player 视图；
   - Web `main.cpp` 仍用 `g_cameraGraphs` + `g_sceneRenderer` 自己的
     capture/record/present 流程。
   这两条是下一步迁移的主体；迁移时用 `SetSceneRecordHook` 保留 ray/particle
   等宿主特有录制。
3. Web `Presentation` 已实现并通过编译检查，待浏览器实机验证；
   Vulkan `Presentation::Present` 先等待帧提交再拷贝上屏。
4. Editor 暂时继续 `CreateEditorRenderHost`；Player 先迁入中立 host，Editor
   之后再迁入。Editor 迁入前需要把 ImGui 输出接到中立 screen UI 快照。

### 4.2 WebGPU 后端

`external/plugins/infernux_web/native/WebGpuBackend.cpp` 已实现
`WebGpuBackend : rhi::Backend`：

- `Initialize(BackendInit)` 采用平台传入的 `WebGpuRhiDevice`，
  不再二次包装 wgpu device；
- `AcquireComputeHost` 包装 `WebGpuComputeQueue`；
- `SubmitGraphics` 用 `WebGpuCommandEncoderContext` + `MakeCommandEncoder`
  把中立录制适配到 `WebGpuComputeQueue::SubmitGraphics`，并转发
  retained/receipt；
- `CreateRenderHost` 返回与 Vulkan 相同的 `NeutralRenderHost`；
- 文件末尾定义 `rhi::CreateBackend()`。

`NeutralRenderHost.cpp` / `PlayerRenderRuntime.cpp` 已用 MSVC + Dawn 头完成
编译检查，并加入 Web 构建源。剩余：

- Web `main.cpp` 的 `Frame()` 改为消费 `PlayerRenderRuntime::RunFrame`；
- 现有 `g_cameraGraphs` / `g_sceneRenderer` / ray page / particle 录制改为
  runtime 的 scene 录制 + `SetSceneRecordHook`；
- `g_rhi` / `g_computeQueue` 的直连调用收敛到 backend 接口；
- 浏览器实机验证 WebGPU adapter、canvas present 与 Player 输出。

### 4.3 删除 Vulkan 专用场景路径

`SceneRenderGraph` / `SceneGraphLowering` / `InxVkCoreModular` 是 Vulkan 资源模型。
生产 host 迁移到中立 runtime 后，按子系统把能力移到 `RhiSceneRenderer`，
最后删除这些文件并把 `check_rhi_boundary` 的 `vk/runtime` 预算归零。
当前 `vk/runtime` 仍有 2994 条 / 54 文件，不能提前删除。

### 4.4 验证

- `python cmake/check_source_manifest.py`
- `python cmake/check_rhi_boundary.py`
- headless GPU smoke：`out/audit-rhi-smoke.py`（`Engine` 构造 → `InitializeCompute`
  → `tick`），覆盖 `rhi::CreateBackend` 与 `Backend` 生命周期。
- 固定帧 cross-backend 对比（`tests/acceptance/compare_render_frames.py`）。
- 硬件 GPU CI 与 Web Chromium/Android 模拟器实机。

## 5. 版本与兼容

`rhi::kBackendApiVersion` 是后端边界版本。修改 `Backend` 的虚表、`ComputeBackendInit`
字段或 `CreateBackend` 签名时递增，并同时重建所有平台后端模块（Windows/Linux
Player、Android、Web、编辑器）和平台插件。只增删 `BackendContext` 内部实现不
改变版本。

## 6. 设计约束

- 不在引擎核心新增后端条件编译；后端差异通过接口、工厂和链接选择表达。
- 一个文件只承担一个角色：`RhiBackend.h` 是契约，`EngineVulkanBackend.cpp`
  是 Vulkan 后端入口，`InxRenderer` 不包含任何后端类型。
- 新增后端时只新增 `xxx_backend/` 实现与一个 `CreateBackend` 定义，不改
  引擎核心源文件。
