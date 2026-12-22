# SceneManager

<div class="class-info">
类位于 <b>infernux.scene</b>
</div>

## 描述

运行时场景加载与卸载管理器。

<!-- USER CONTENT START --> description

**预加载与切换**

1. 在 Play 或 Player 中调用一次 `prepare_scene(scene)`。返回 `True` 表示请求已接受，此时当前场景仍在运行。
2. 在后续帧用 `is_scene_prepared()` 检查进度。不要在循环中阻塞等待。若请求已结束且场景仍未准备好，检查场景路径和加载错误。
3. 到达切换点时调用 `activate_prepared_scene()`。返回成功表示已请求发布，目标相机的首帧可能稍后才完成。

默认的 `LoadSceneMode.SINGLE` 会替换当前场景。要保留现有场景，请在准备时传入 `infernux.scene.LoadSceneMode.ADDITIVE`。用 `set_active_scene()` 选择新对象所属的场景，离开时用 `unload_scene()` 卸载指定场景。

<!-- USER CONTENT END -->

## 属性

| 名称 | 类型 | 描述 |
|------|------|------|
| active_scene | `Optional[object]` |  *(只读)* |

<!-- USER CONTENT START --> properties

<!-- USER CONTENT END -->

## 静态方法

| 方法 | 描述 |
|------|------|
| `static SceneManager.get_active_scene() → Optional[object]` | 获取当前活动场景。 |
| `static SceneManager.get_scene_by_name(name: str) → Optional[object]` | Get a loaded scene by its name. |
| `static SceneManager.get_scene_by_world_id(world_id: int) → Optional[object]` | 按稳定的运行时世界 ID 查找已加载场景。 |
| `static SceneManager.get_scene_by_build_index(build_index: int) → Optional[object]` | 按构建列表索引查找已加载场景。 |
| `static SceneManager.get_scene_at(index: int) → Optional[object]` | 按索引获取已加载的场景。 |
| `static SceneManager.set_active_scene(scene: object) → None` | 设置当前活动场景。 |
| `static SceneManager.unload_scene(scene: object) → None` | 卸载指定场景。 |
| `static SceneManager.move_game_object_to_scene(game_object: object, destination: object) → None` | 把根对象及其子树移动到另一已加载场景，保留对象身份。 |
| `static SceneManager.load_scene(scene: Union[int, str], mode: LoadSceneMode = ...) → bool` | 按名称或路径加载场景。 |
| `static SceneManager.wait_for_load_scene(scene: Union[int, str], mode: LoadSceneMode = ...) → bool` | 异步准备场景，就绪后自动切换。 |
| `static SceneManager.prepare_scene(scene: Union[int, str], mode: LoadSceneMode = ...) → bool` | 在后台准备场景，等待显式激活。 |
| `static SceneManager.is_scene_prepared() → bool` | 检查待激活的场景能否发布。 |
| `static SceneManager.activate_prepared_scene() → bool` | 请求发布预加载的场景。 |
| `static SceneManager.process_pending_load() → None` | 处理待执行的加载请求。 |
| `static SceneManager.is_scene_load_pending() → bool` | 检查是否有排队或执行中的场景加载请求。 |
| `static SceneManager.get_scene_count() → int` | 获取已加载的场景数量。 |
| `static SceneManager.get_scene_count_in_build_settings() → int` | 返回构建设置中的场景总数。 |
| `static SceneManager.get_scene_name(build_index: int) → Optional[str]` | 按构建索引获取场景名称。 |
| `static SceneManager.get_scene_path(build_index: int) → Optional[str]` | 按构建索引获取场景路径。 |
| `static SceneManager.get_build_index(name: str) → int` | 按场景名称获取构建索引。 |
| `static SceneManager.get_all_scene_names() → List[str]` | 列出构建中的全部场景名称。 |
| `static SceneManager.dont_destroy_on_load(game_object: object) → None` | 标记场景切换时要保留的对象。 |

<!-- USER CONTENT START --> static_methods

<!-- USER CONTENT END -->

## 示例

<!-- USER CONTENT START --> example
> **示例状态：** 当前尚未为此符号验证 0.4.8 示例。请以上方签名为准；不要根据其他引擎中的同名 API 推测行为。
<!-- USER CONTENT END -->

## 另请参阅

<!-- USER CONTENT START --> see_also

<!-- USER CONTENT END -->
