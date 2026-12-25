# RenderPassBuilder

<div class="class-info">
class in <b>infernux.rendergraph</b>
</div>

## Description

Fluent builder for constructing a render pass.

<!-- USER CONTENT START --> description

**Bind a GPU buffer to a fullscreen effect**

In a `shader.fullscreen` subclass in a `.frag.py` asset, declare `values = shader.input("Values", shader.Buffer[shader.uint])`. Read an element with `self.values[index]` inside `main`.

Call `render_pass.set_buffer("values", graph.import_buffer("source_values", gpu_buffer))`. The first argument matches the shader field `values`. The name `source_values` identifies the graph resource. The pass declares a fragment storage read. Keep the buffer alive until the draw finishes. See [Shader](Shader.md) and [RenderGraph](RenderGraph.md).

<!-- USER CONTENT END -->

## Constructors

| Signature | Description |
|------|------|
| `RenderPassBuilder.__init__(name: str, graph: RenderGraph | None = ...) → None` |  |

<!-- USER CONTENT START --> constructors

<!-- USER CONTENT END -->

## Properties

| Name | Type | Description |
|------|------|------|
| name | `str` | The name of this render pass. *(read-only)* |

<!-- USER CONTENT START --> properties

<!-- USER CONTENT END -->

## Public Methods

| Method | Description |
|------|------|
| `read(texture: str | TextureHandle) → RenderPassBuilder` | Declare a texture as a read dependency for this pass. |
| `write_color(texture: str | TextureHandle, slot: int = ...) → RenderPassBuilder` | Declare a color attachment output for this pass. |
| `write_depth(texture: str | TextureHandle) → RenderPassBuilder` | Declare a depth attachment output for this pass. |
| `write_resolve(texture: str | TextureHandle) → RenderPassBuilder` | Resolve color slot 0 into a single-sample texture. |
| `read_buffer(buffer: str | BufferHandle, usage: str = ...) → RenderPassBuilder` | Declare a storage, indirect, or transfer buffer read. |
| `write_buffer(buffer: str | BufferHandle, usage: str = ...) → RenderPassBuilder` | Declare a storage or transfer buffer write. |
| `set_side_effect(enabled: bool = ...) → RenderPassBuilder` | Retain this pass for externally observable work. |
| `set_texture(sampler_name: str, texture: str | TextureHandle) → RenderPassBuilder` | Bind a texture to a sampler input for this pass. |
| `set_buffer(resource_name: str, buffer: str | BufferHandle) → RenderPassBuilder` | Bind a read-only uint32 GPU buffer to a fullscreen shader resource. |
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

## Operators

| Method | Returns |
|------|------|
| `__repr__() → str` | `str` |

<!-- USER CONTENT START --> operators

<!-- USER CONTENT END -->

## Example

<!-- USER CONTENT START --> example
> **Example status:** No curated example has been verified for this symbol in 0.4.8. Use the signatures above; do not infer behavior from similarly named APIs in other engines.
<!-- USER CONTENT END -->

## See Also

<!-- USER CONTENT START --> see_also

<!-- USER CONTENT END -->
