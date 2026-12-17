# 插件

Infernux 的插件就是 InxPackage。Python、原生库、Wasm、Java 资源、材质、Shader、网页或任意文件都可以携带。

## 本地开发

本地导出时，用户选中的目录本身就是包根：

```text
abc/
  runtime/          # Editor 和 Player 都可用
  editor/           # 只供 Editor 使用
  plugin_pages/     # 插件窗口中的独立页面
  materials/
  shaders/
  web/
```

`inx_package.json` 可以不写。缺失时由 export 生成包内 metadata，默认 `name` 和 `reference` 取用户命名的 `.inxpkg` 文件名。例如把 `abc/` 导出为 `physics_tools.inxpkg`，默认身份就是 `physics_tools`。只有需要明确 metadata 时才写：

```json
{
  "reference": "studio/vfx-kit",
  "name": "VFX Kit",
  "version": "1.0.0",
  "engine": ">=0.4,<0.5",
  "intro": "Reusable visual effects."
}
```

manifest 目前不声明 `requirements` 或 `dependencies`。可选的 `requirements.txt` 只按固定文件名识别。

在 Editor 中打包时，在 Project/File Manager 中选中包根文件夹，右键选择**导出 InxPackage...**，再指定目标位置。被选中的文件夹本身就是包根，不要额外套一层目录。生成后可在 Project 中双击 `.inxpkg`，安装前检查角色、路径与 GUID。

在 File Manager 中多选文件或目录后导出，会保留选中项相对于共同父目录的路径。普通内容导入时直接在 `Assets/Plugins` 下展开，不会按包名额外套一层目录。例如同时选择 `materials/` 和 `web/`，导入结果就是 `Assets/Plugins/materials/` 和 `Assets/Plugins/web/`。

## Git 仓库结构

Git 仓库只比本地包根多一层：

```text
vfx-kit/
  README.md          # 只给 GitHub 看，不进入包
  package.py         # 只依赖 Python 标准库的打包器
  CMakeLists.txt     # 可选作者构建，不进入包
  package/           # 唯一会进入 .inxpkg 的目录
    inx_package.json
    runtime/
    editor/
    plugin_pages/
    native/backend.pyd
    web/module.wasm
```

外层仓库不限制语言和构建工具。CMake、Cargo、Gradle、npm 或其它构建只需把最终产物放进 `package/`。打包器不会按扩展名猜用途，已知和未知文件都只是字节；目录位置决定所有权与 Player 导出规则。

可在任意工作目录运行 `python package.py [目标.inxpkg]`。脚本只依赖 Python 标准库并直接写出原生 InxPack 格式，因此作者的打包机器无需安装 Infernux 或 C++ 工具链。省略目标时，包会以仓库目录名写到脚本旁边；输入字节与元数据相同时，两次构建的归档字节完全一致。

## 安装路由

| 包内路径 | 项目位置 | Player |
|---|---|---|
| `runtime/...` | `Packages/<reference>/runtime/...` | 进入 |
| `editor/...` | `Packages/<reference>/editor/...` | 不进入 |
| `plugin_pages/...` | `Packages/<reference>/plugin_pages/...` | 不进入 |
| `requirements.txt` | `Packages/<reference>/requirements.txt` | 不进入 |
| 其它所有内容 | `Assets/Plugins/...` | 进入 |

包内 `runtime`、`editor`、`plugin_pages` 必须精确小写。项目若已有作者使用的 `Runtime` 或 `Editor` 目录，导入会沿用该角色目录的实际拼写，不另建大小写变体，也不移动作者文件；若同一角色已存在多个大小写变体，需先由作者解决歧义。

卸载按 GUID 追踪包拥有的文件，即使用户移动或修改了文件，只要所有权仍属于该包，卸载仍会删除它，并在同一事务内清理这些脚本派生的字节码缓存。已转移给其它包的共享文件、用户自行新增的文件及其缓存会保留。

导入面板可以按文件勾选。之后重新打开同一版本、同一 GUID 成员清单的包，可补选之前未安装的文件，无需先卸载；已有文件的用户修改、所有权与插件启用状态保持不变，也不重复安装 Python 依赖。版本或成员清单不同仍属于更换包，不会自动覆盖。新增目标与另一 GUID 冲突时明确报错；新增文件写入失败会撤销本次新增内容，不删除原安装。

## 显式版本更新

点击插件窗口工具栏的**刷新官方列表**即可获取最新的官方仓库列表，无需重装引擎。这是后台元数据下载，不会更新已安装插件。列表保存在 Hub 的共享插件库中，之后编辑器启动直接读取本地列表，不访问网络；从未下载过列表时，使用引擎自带的初始列表。下载或校验失败会保留已有列表和安装版本。

官方列表由 Infernux 下载服务发布。四个平台插件原先指向引擎子目录的地址会解析到独立仓库；该兼容映射不会改写已安装版本的锁定记录，也不会替换本地作者源。

已安装的 GitHub 插件可以在**版本**页中点击**检查版本**，选择兼容的发布版本，再点击**更新到所选版本**。检查和下载不会改变项目当前安装版本。发布说明对应所选版本，也可以明确选择较早的兼容版本。

更新复用安装事务，不会先卸载插件。已有 GUID、启用状态、用户新增文件、自定义导入设置和用户移动后的资产位置都会保留。选择性导入仍保持原先的选择，新版本新增成员会进入项目。插件作者发布新版本时必须保留已有资产的 GUID；作者重命名资产时，仍位于原始位置的资产会跟随新布局，用户已移动的资产则保留当前位置。

覆盖或删除带有本地内容修改的文件前，必须明确确认。如果原版本缓存包已被清理，无法确认现有文件是否未经修改，也会先要求确认。多个插件共用的资产发生冲突时，不允许强制覆盖。文件或安装记录发布失败会恢复原安装。本地作者插件继续通过编辑、刷新生效，不会被远端版本替换。

## 插件说明页

只有 `plugin_pages/` 下的 markdown 或文本会成为插件窗口内容。仓库根部 README 和许可证只是仓库文档，不再被读取成插件页面。中文文件在扩展名前加 `.zh-CN`，例如 `guide.zh-CN.md`；图片使用相对路径并留在包根内。

## Hub 共享存储

插件安装使用的 pip 下载/构建缓存默认位于 Hub Shared 下的 `Cache/Python/Pip/`；源码启动 Hub 同样适用。直接启动 Editor、未指定 Hub Shared 时，该缓存位于当前项目的 `Cache/Python/Pip/`。显式 `PIP_CACHE_DIR` 保持有效，不修改用户的全局 pip 配置，也不自动搬移或清除已有系统缓存。pip 临时构建文件和生成的 requirements 文件属于当前项目的 `Cache/Plugins/.staging/`，安装结束（包括失败）即清理；不会改变 Editor 进程本身的临时目录。

Hub 管理的插件库、Android Kit、Python 运行时、引擎版本和下载内容默认位于安装目录的 `InfernuxHubData/Shared/`。源码运行 `packaging/launcher.py` 时，位置为仓库内的 `packaging/InfernuxHubData/Shared/`，不取决于当前工作目录。`INFERNUX_SHARED_DATA_ROOT` 可显式指定共享位置，Hub 会将其传给启动的 Editor；`INFERNUX_PACKAGE_CACHE_ROOT` 仍可单独指定插件缓存。

项目记录和编辑器偏好仍属于小体积用户状态，使用 `INFERNUX_DATA_ROOT`；项目缓存留在项目内。安装器升级和失败回滚保留 Shared，更新包不会拥有其中的内容。Windows 安装器只为安装账户授予 Shared 的可继承修改权限，不放宽程序目录权限。

旧用户数据目录不会自动搬移或删除。已有部署在完成迁移前，可显式将 `INFERNUX_SHARED_DATA_ROOT` 指向原先存放 `Library`、`PlatformKits`、`Runtimes`、`Engines` 的根目录；这不是运行失败后的自动回退。直接启动、没有 Hub 环境的独立 Editor 仍可使用原有用户数据根。

Hub 设置页提供“迁移旧版共享资源”：先显示来源、目标和逐项清单，确认后在后台移动完整的 Python 运行时、Android Kit、引擎版本、插件包与已完成的 Python 下载归档。请先关闭编辑器、构建和下载；仍打开的已登记项目会阻止迁移。已有同名目标会整项跳过，旧副本保留，不合并或覆盖。跨盘复制完成后才移除原项，复制失败保留原项并明确报告；已经完成的项留在新位置。项目、用户状态、未完成下载和更新暂存区不参与迁移；单独配置插件缓存路径时不迁移该缓存。插件使用原有相对缓存引用，无需改写项目注册表。

卸载只移除 Hub 程序文件，保留 Shared 与项目记录。Windows 由独立系统 PowerShell 进程等待 Hub 退出后执行；清理出错会明确报告，不会提前宣称删除成功。保留安装标记使重装可以继续使用原有共享资源。

## 代码与 Player

生命周期代码继承 `InxPreload`。包内 Python 使用显式相对导入，每个已安装插件拥有隔离且确定的模块命名空间。`runtime/` 参与玩法组件加载和热刷新；`editor/` 只由 Editor 生命周期加载。

直接在 `Packages/<name>/runtime/` 编写本地包，不需要先安装自己才能构建 Player。构建会包含当前已索引的 runtime 文件及编译后的预载脚本，不会改写项目的安装所有权记录。简单包可以不写 manifest；`Packages/studio/tool/` 这样的命名空间目录需用 `inx_package.json` 明确包边界。即使 manifest 为未来分发 `.inxpkg` 指定了不同 reference，Player 仍保持当前项目目录对应的模块身份。

这里没有 include/exclude fallback 清单。`.pyd` 或 `.wasm` 放在 `runtime/` 就属于运行时，放在 `editor/` 就只属于编辑器。材质、Shader、HTML 和其它普通资产安装到 `Assets/Plugins`，再通过正常资产管线进入 Player。

Player 构建会把项目脚本和所有已启用插件的 `runtime/` 脚本编译到唯一的 GUID 映射与 `RuntimeTypeRegistry.json` 中。插件组件、嵌套 `SerializableObject`、生命周期方法、启动预热以及序列化字段结构与项目代码使用同一份注册表，插件作者无需另写 Player 类型注册。运行时脚本如果没有冻结资产 GUID 或稳定的包模块身份，构建会直接报告具体路径并停止。

## Preload、热重载与资源所有权

Editor 和 Player 都需要的服务使用 runtime `InxPreload`；面板、命令、导入器、本地 HTTP 工具等创作服务使用独立的 Editor preload。runtime preload 不应再用条件分支导入 Editor 模块，目录边界已经准确表达平台契约。

`preload(context)` 取得进程资源，`unload()` 释放插件自行管理的状态。其它可逆资源应在取得后立刻通过 `context.add_cleanup(callback)` 登记。清理函数会在 `unload()` 后按登记逆序各运行一次；如果 `preload()` 中途失败也会运行。HTTP 服务、线程、文件监听、事件订阅与回调因此和 preload 共享同一个事务生命周期。

```python
class ToolPreload(inx.InxPreload):
    def preload(self, context: inx.PreloadContext) -> None:
        service = start_service()
        context.add_cleanup(service.stop)

    def unload(self) -> None:
        pass
```

热重载会先解析候选代码。候选存在语法错误时，当前正常运行的版本不会被卸载；有效替换才会依次卸载旧生命周期、移除其拥有的 Editor 贡献与包模块，再发布新版本。公共 `infernux` 模块在进程内保持同一对象身份；插件如果替换 `sys.modules["infernux"]`，该候选会被拒绝。

`requirements.txt` 会在 preload 前完成安装。插件确实需要 `torch` 等大型依赖时，可以在 preload 中导入，让一次性加载发生在场景脚本前，而不是第一次 Play 操作时。引擎会自动检测 preload 新载入的原生 Python 扩展，并在替换或卸载前要求重启 Editor。只有其它无法撤销的进程状态才主动调用 `context.require_restart(reason)`；纯 Python 服务或能够完整限时关闭的 Flask 服务应使用 `add_cleanup`，不需要重启。

Editor 专用 Flask 窗口应绑定 `127.0.0.1`，让操作系统分配可用端口，关闭 Flask 开发重载器，在插件拥有的线程中运行；清理函数必须 shutdown、等待线程退出并关闭 socket。除非 Player 明确需要提供该服务，否则服务端和浏览器 UI 都放在 `editor/`。

## 编辑器命令与快捷键

请在编辑器预载脚本的导入阶段或 `preload(context)` 中注册工具。面板、`EditorCommandRegistry.register()` 注册的命令和 `ShortcutRouter.register()` 注册的快捷键都归属当前预载脚本：重载时先移除旧注册，禁用、卸载插件或关闭项目时一并清理。命令和快捷键 ID 应稳定且带有包名前缀；不能通过 `replace=True` 覆盖其它插件或引擎的注册。

例如在 `preload(context)` 中：

```python
import infernux as inx

inx.editor.EditorCommandRegistry.instance().register(inx.editor.EditorCommand(
    "studio.level.create", self.create_level,
    display_name="创建关卡", default_shortcut="Ctrl+Alt+K",
    can_execute=self.can_create_level,
))
inx.editor.ShortcutRouter.instance().register(inx.editor.ShortcutBinding(
    "studio.level.create", inx.editor.KeyChord.parse("Ctrl+Alt+K"),
    binding_id="studio.level.create.shortcut",
))
```

两个回调都接收 `CommandContext`。`default_shortcut` 用于显示提示，实际按键路由由快捷键绑定负责。切换快捷键设置不会清空插件独立注册的绑定。`ShortcutBinding.owner_id` 表示面板或输入焦点范围，不是插件归属。不要等到任意后续回调中才注册工具，那时已不在预载归属范围内。

## Editor 面板位置与插件词条

`@editor_panel` 和 `@editor_window` 的 `menu_path` 使用斜杠分隔，可声明任意实用
深度。每一段都是作者提供的默认显示文本。平行的 `menu_path_keys` 元组按级提供可选
词条键，空条目表示保持默认文本。引擎拥有的菜单级使用 `menu.extensions` 等引擎键，
插件拥有的菜单级使用包自己的命名空间键。

插件的 Editor 词条表固定放在 `editor/translations.json`，使用
`infernux.editor_translations` schema，包含全部受支持的 Editor 语言，并在每种语言中
声明完全相同的键集合。包生命周期会在导入 Editor preload 前发布该表，并在热重载、禁用、
卸载及关闭项目时移除。与引擎或其它包发生键冲突会明确失败。Player Cook 会随整个
`editor/` 角色排除该词条表。

## 按作者路径读取资产

`inx.Application.asset_path("Assets/Data/message.txt")` 和 `inx.Application.asset_path("Packages/studio/server/runtime/config.json")` 使用同一个通用资产读取入口，不限于某种语言或 `Resources` 目录。Editor 解析 `Assets` 或 `Packages` 中的作者文件；Player 通过构建时冻结的作者路径、GUID 和 Cook 产物绑定解析，找不到绑定会明确失败，不会扫描松散文件来补齐。

这个入口返回实际文件路径，可交给 `Path(...).read_text(encoding="utf-8")` 等读取函数。插件的 `preload()` 执行前，Player 已准备好这份资产目录，因此预载代码也可以读取 Cook 后的资产。路径只是查找键，作者目录不必原样存在于发行包旁边。

## 随桌面 Player 公开分发文件

Windows 和 Linux 项目可在 `ProjectSettings/PlayerFiles.json` 逐项列出随游戏发布的文档、模组示例和参考数据。以下配置会在程序旁创建 `Mods` 目录。

```json
{
  "version": 1,
  "files": [
    {"source": "PlayerFiles/Mods/README.md", "path": "Mods/README.md"},
    {"source": "Assets/Data/Languages/en.json", "path": "Mods/SDK/Reference/en.json"}
  ]
}
```

源文件须在项目的 `PlayerFiles/` 或 `Assets/` 内，路径使用正斜线。每项对应一个文件。目录、通配符、链接、越界路径、重名目标和已由构建产物占用的顶层目录会导致导出失败。未提供清单时保持默认布局。

清单中的副本在封装结束后写入，并在发布前检查目录成员。玩家可以直接读写这些副本。游戏内的 `asset_path` 仍按冻结的资产目录解析。程序需要主动读取外部文件，并自行管理模组的启用和信任。开发笔记、生产源稿和本机进度放在运行资源目录外。

## 运行时原始资源

需要以原始文件形式交给外部运行时或库的内容放在 `runtime/`，例如 JAR、JSON、Wasm、词表或一整棵带相对 `include` 的目录。构建 Player 时会逐字节保留这棵目录及其相对结构；不要依赖当前工作目录，也不要从生命周期脚本的 `__file__` 推断安装位置。

普通玩法脚本通过 `inx.Application.package_path("studio/server", "runtime/server.jar")` 取得当前目标上的真实只读路径。`InxPreload.preload(context)` 内可用 `context.package_path("runtime/server.jar")`，不必重复 package reference。Windows/Linux/Android 从密封内容包准备产品私有的运行内容目录，Web 使用 Emscripten 虚拟文件系统；返回路径不承诺位于发行包旁边。接收文件路径并自行解析相对导入的库可以使用保留的包内目录结构。取得路径不代表目标平台能执行该文件：例如 Web 不能通过文件路径启动 Java 或原生 exe。

最终 Player 以 `Content.inxpkg` 等二进制包交付项目内容，不直接在发行目录中展开 `Assets`、`Library` 或 `Packages`。这是内容封装，并不承诺不可逆加密；需要文件系统的运行时会在产品私有位置准备内容。

`package_path` 只解析当前已安装且已进入 Player 的包内容，并拒绝绝对路径、盘符和 `..` 越界；资源缺失会明确失败。该路径是只读发布内容，运行时生成或修改的数据应写入 `inx.Application.persistent_data_path()`。

Player 中的 `package_path` 与 `asset_path` 共用冻结资产目录，不能通过往私有目录中放入同名松散文件来补齐缺失的 binding。`package_path("studio/server", "runtime/data")` 也可返回已发布原始资源的目录：目录成员关系来自构建时登记的资产，目录内的 JSON 可以继续用相对文件名读取旁边的 TXT 等文件。未发布的目录不能解析；普通 `asset_path` 仍只返回文件。
