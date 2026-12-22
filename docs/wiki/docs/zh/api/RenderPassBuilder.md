# RenderPassBuilder

<div class="class-info">
类位于 <b>infernux.rendergraph</b>
</div>

## 描述

渲染 Pass 构建器。链式 API 定义输入输出。

<!-- USER CONTENT START --> description

**为全屏效果绑定 GPU 缓冲区**

在 `.frag.py` 的 `shader.fullscreen` 子类中声明 `values = shader.input("Values", shader.Buffer[shader.uint])`，在 `main` 中通过 `self.values[index]` 读取元素。

在渲染图中调用 `render_pass.set_buffer("values", graph.import_buffer("source_values", gpu_buffer))`。第一个参数对应着色器的字段名 `values`，`source_values` 是图内资源名。绑定会声明一次片元阶段的存储读取。保持缓冲区有效，直到使用它的绘制完成。参阅 [Shader](Shader.md) 和 [RenderGraph](RenderGraph.md)。

<!-- USER CONTENT END -->

## 构造函数

| 签名 | 描述 |
|------|------|
| `RenderPassBuilder.__init__(name: str, graph: RenderGraph | None = ...) → None` |  |

<!-- USER CONTENT START --> constructors

<!-- USER CONTENT END -->

## 属性

| 名称 | 类型 | 描述 |
|------|------|------|
| name | `str` | The name of this render pass. *(只读)* |

<!-- USER CONTENT START --> properties

<!-- USER CONTENT END -->

## 公共方法

| 方法 | 描述 |
|------|------|
| `read(texture: str | TextureHandle) → RenderPassBuilder` | 声明此 Pass 读取某纹理。 |
| `write_color(texture: str | TextureHandle, slot: int = ...) → RenderPassBuilder` | Declare a color attachment output for this pass. |
| `write_depth(texture: str | TextureHandle) → RenderPassBuilder` | Declare a depth attachment output for this pass. |
| `write_resolve(texture: str | TextureHandle) → RenderPassBuilder` | Resolve color slot 0 into a single-sample texture. |
| `read_buffer(buffer: str | BufferHandle, usage: str = ...) → RenderPassBuilder` | Declare a storage, indirect, or transfer buffer read. |
| `write_buffer(buffer: str | BufferHandle, usage: str = ...) → RenderPassBuilder` | Declare a storage or transfer buffer write. |
| `set_side_effect(enabled: bool = ...) → RenderPassBuilder` | Retain this pass for externally observable work. |
| `set_texture(sampler_name: str, texture: str | TextureHandle) → RenderPassBuilder` | Bind a texture to a sampler input for this pass. |
| `set_buffer(resource_name: str, buffer: str | BufferHandle) → RenderPassBuilder` | 将只读 uint32 GPU buffer 绑定到全屏 shader 资源。 |
| `set_textures(bindings: Mapping[str, object]) → RenderPassBuilder` | Bind multiple textures to sampler inputs for this pass. |
| `set_clear(color: Optional[Tuple[float, float, float, float]] = ..., depth: Optional[float] = ...) → RenderPassBuilder` | Set clear values for color and/or depth attachments. |
| `draw_renderers(queue_range: Tuple[int, int] = ..., sort_mode: str = ..., pass_tag: str = ..., override_material: str = ..., material_pass: str = ..., material_filter: str = ..., renderer_selection: RendererSelection | None = ...) → RenderPassBuilder` | Draw visible renderers filtered by queue range. |
| `draw_skybox() → RenderPassBuilder` | Draw the skybox in this pass. |
| `draw_shadow_casters(queue_range: Tuple[int, int] = ..., light_index: int = ..., shadow_type: str = ...) → RenderPassBuilder` | Draw shadow-casting geometry for a light. |
| `draw_screen_ui(list: str | int = ...) → RenderPassBuilder` | Draw screen-space UI elements in this pass. |
| `draw_world_ui(layer_mask: int = ...) → RenderPassBuilder` | Draw selected GameObject layers, also respecting Camera culling and pass depth. |
| `fullscreen_quad(shader: str, depth_test: DepthCompare | None = None, depth_write: bool = False, alpha_blend: bool = False) → RenderPassBuilder` | Draw a fullscreen triangle with explicit optional depth/blend state. |
| `copy_texture(source: str | TextureHandle, destination: str | TextureHandle) → RenderPassBuilder` | Copy one graph texture into another in a copy pass. |
| `copy_buffer(source: str | BufferHandle, destination: str | BufferHandle, byte_count: int = ...) → RenderPassBuilder` | Copy bytes between graph buffers in a copy pass. |
| `present(source: str | TextureHandle) → RenderPassBuilder` | Export a graph texture from a present pass. |
| `set_param(name: str, value: float) → RenderPassBuilder` | Set a push-constant parameter for this pass. |

<!-- USER CONTENT START --> public_methods

<!-- USER CONTENT END -->

## 运算符

| 方法 | 返回值 |
|------|------|
| `__repr__() → str` | `str` |

<!-- USER CONTENT START --> operators

<!-- USER CONTENT END -->

## 示例

<!-- USER CONTENT START --> example
> **示例状态：** 当前尚未为此符号验证 0.4.8 示例。请以上方签名为准；不要根据其他引擎中的同名 API 推测行为。
<!-- USER CONTENT END -->

## 另请参阅

<!-- USER CONTENT START --> see_also

<!-- USER CONTENT END -->
