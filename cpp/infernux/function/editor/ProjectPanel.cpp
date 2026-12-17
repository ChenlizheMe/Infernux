#include "ProjectPanelInternal.h"

namespace infernux
{

// ════════════════════════════════════════════════════════════════════
// Static extension sets
// ════════════════════════════════════════════════════════════════════

static const std::unordered_set<std::string> sImageExtensions = [] {
    std::unordered_set<std::string> result;
    for (const auto extension : asset_formats::kTextureExtensions)
        result.emplace(extension);
    return result;
}();

static const std::unordered_set<std::string> sMaterialExtensions = {".mat"};

static const std::unordered_set<std::string> sModelExtensions = [] {
    std::unordered_set<std::string> result;
    for (const auto extension : asset_formats::kMeshExtensions)
        result.emplace(extension);
    return result;
}();

static const std::unordered_set<std::string> sHiddenExtensions = {".meta",        ".pyc",    ".pyo",       ".tmp",
                                                                  ".inxparticle", ".inxtex", ".inxvfield", ".inxsdf"};

static const std::unordered_set<std::string> sHiddenFiles = {"imgui.ini"};

bool ProjectPanel::IsImageExt(const std::string &ext)
{
    return sImageExtensions.count(ext) > 0;
}
bool ProjectPanel::IsMaterialExt(const std::string &ext)
{
    return sMaterialExtensions.count(ext) > 0;
}
bool ProjectPanel::IsModelExt(const std::string &ext)
{
    return sModelExtensions.count(ext) > 0;
}

// ════════════════════════════════════════════════════════════════════
// Static data: Icon map
// ════════════════════════════════════════════════════════════════════

const std::unordered_map<std::string, std::string> &ProjectPanel::GetIconMap()
{
    static const std::unordered_map<std::string, std::string> map = [] {
        std::unordered_map<std::string, std::string> result = {
            {"__dir__", "folder"},
            {".py", "script_py"},
            {".pyi", "script_py"},
            {".pyc", "script_py"},
            {".pyd", "script_py"},
            {".vert", "shader_vert"},
            {".frag", "shader_frag"},
            {".hlsl", "shader_hlsl"},
            {".glsl", "shader_glsl"},
            {".shadingmodel", "shadingmodel"},
            {".ttf", "font"},
            {".otf", "font"},
            {".txt", "text"},
            {".json", "json"},
            {".yaml", "config"},
            {".yml", "config"},
            {".toml", "config"},
            {".ini", "config"},
            {".csv", "csv"},
            {".md", "readme"},
            {".mat", "material"},
            {".physicmaterial", "physic_material"},
            {".scene", "scene"},
            // Scene prefabs still use the mesh-preview pipeline when possible;
            // this named icon is only shown for UI prefabs and pending previews.
            {".prefab", "prefab"},
            {".animclip2d", "animclip2d"},
            {".animclip3d", "animclip3d"},
            {".animfsm", "animfsm"},
            {".animtimeline", "timeline"},
            {".timelinefsm", "timeline_fsm"},
            {".particlegraph", "particle_graph"},
            {".inxdata", "data_asset"},
            {".inm", "neural_model"},
            {".rendertexture", "rendertexture"},
            {".effect", "render_effect"},
            {".effectgroup", "render_effect_group"},
            {".inxpkg", "package"},
            {".zip", "archive"},
            {".7z", "archive"},
            {".rar", "archive"},
            {".tar", "archive"},
            {".gz", "archive"},
            {".dll", "binary"},
            {".exe", "binary"},
            {".so", "binary"},
            {".bin", "binary"},
        };
        for (const auto extension : asset_formats::kTextureExtensions)
            result.emplace(std::string(extension), "texture");
        for (const auto extension : asset_formats::kMeshExtensions)
            result.emplace(std::string(extension), "model_3d");
        for (const auto extension : asset_formats::kAudioExtensions)
            result.emplace(std::string(extension), "audio");
        for (const auto &kind : asset_formats::kShaderSourceKinds)
            result.emplace(kind.suffix, kind.icon);
        return result;
    }();
    return map;
}

// ════════════════════════════════════════════════════════════════════
// Static data: Drag-drop maps
// ════════════════════════════════════════════════════════════════════

const std::unordered_map<std::string, ProjectPanel::DragDropInfo> &ProjectPanel::GetDragDropMap()
{
    static const std::unordered_map<std::string, DragDropInfo> map = [] {
        std::unordered_map<std::string, DragDropInfo> result = {
            {".py", {"SCRIPT_FILE", "Script"}},
            {".mat", {"MATERIAL_FILE", "Material"}},
            {".physicmaterial", {"PHYSIC_MATERIAL_FILE", "PhysicMaterial"}},
            {".vert", {"SHADER_FILE", "Shader"}},
            {".frag", {"SHADER_FILE", "Shader"}},
            {".glsl", {"SHADER_FILE", "Shader"}},
            {".hlsl", {"SHADER_FILE", "Shader"}},
            {".ttf", {"FONT_FILE", "Font"}},
            {".otf", {"FONT_FILE", "Font"}},
            {".scene", {"SCENE_FILE", "Scene"}},
            {".animclip2d", {"ANIMCLIP_FILE", "2D AnimClip"}},
            {".animclip3d", {"ANIMCLIP3D_FILE", "3D AnimClip"}},
            {".animfsm", {"ANIMFSM_FILE", "AnimFSM"}},
            {".particlegraph", {"PARTICLE_GRAPH_FILE", "Particle Graph"}},
            {".inxdata", {"DATA_ASSET_FILE", "Data Asset"}},
            {".rendertexture", {"RENDER_TEXTURE_FILE", "Render Texture"}},
            {".effect", {"RENDER_EFFECT_FILE", "Render Effect"}},
            // Effect assets and groups occupy the same RenderStack slot type.
            {".effectgroup", {"RENDER_EFFECT_FILE", "Render Effect Group"}},
            {".animtimeline", {"ANIMTIMELINE_FILE", "Timeline"}},
            {".timelinefsm", {"TIMELINEFSM_FILE", "TimelineFSM"}},
        };
        for (const auto extension : asset_formats::kTextureExtensions)
            result.emplace(std::string(extension), DragDropInfo{"TEXTURE_FILE", "Texture"});
        for (const auto extension : asset_formats::kMeshExtensions)
            result.emplace(std::string(extension), DragDropInfo{"MODEL_FILE", "Model"});
        for (const auto extension : asset_formats::kAudioExtensions)
            result.emplace(std::string(extension), DragDropInfo{"AUDIO_FILE", "Audio"});
        for (const auto &kind : asset_formats::kShaderSourceKinds)
            result.emplace(kind.suffix, DragDropInfo{kind.dragPayload.data(), "Shader"});
        return result;
    }();
    return map;
}

const std::unordered_map<std::string, ProjectPanel::GuidDragDropInfo> &ProjectPanel::GetGuidDragDropMap()
{
    static const std::unordered_map<std::string, GuidDragDropInfo> map = [] {
        std::unordered_map<std::string, GuidDragDropInfo> result = {
            {".prefab", {"PREFAB_GUID", "PREFAB_FILE", "Prefab"}},
        };
        for (const auto extension : asset_formats::kMeshExtensions)
            result.emplace(std::string(extension), GuidDragDropInfo{"MODEL_GUID", "MODEL_FILE", "Model"});
        return result;
    }();
    return map;
}

const std::vector<std::string> &ProjectPanel::GetMoveAcceptTypes()
{
    static const std::vector<std::string> types = [] {
        std::unordered_set<std::string> pathTypes;
        std::unordered_set<std::string> guidTypes;
        for (auto &[_, info] : GetDragDropMap())
            pathTypes.insert(info.payloadType);
        for (auto &[_, info] : GetGuidDragDropMap()) {
            pathTypes.insert(info.pathPayloadType);
            guidTypes.insert(info.guidPayloadType);
        }
        pathTypes.insert(DRAG_TYPE_PROJECT_ITEM);
        std::vector<std::string> result;
        result.reserve(pathTypes.size() + guidTypes.size());
        for (auto &t : pathTypes)
            result.push_back(t);
        for (auto &t : guidTypes)
            result.push_back(t);
        return result;
    }();
    return types;
}

// ════════════════════════════════════════════════════════════════════
// Filtering
// ════════════════════════════════════════════════════════════════════

bool ProjectPanel::ShouldShow(const std::string &name)
{
    if (name.empty())
        return false;
    if (sHiddenFiles.count(name) > 0)
        return false;
    // Check hidden prefixes: '.', '__'
    if (name[0] == '.')
        return false;
    if (name.size() >= 2 && name[0] == '_' && name[1] == '_')
        return false;
    // Check extension
    auto dot = name.rfind('.');
    if (dot != std::string::npos) {
        std::string ext = name.substr(dot);
        for (auto &c : ext)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (sHiddenExtensions.count(ext) > 0)
            return false;
    }
    return true;
}

// ════════════════════════════════════════════════════════════════════
// Path utilities
// ════════════════════════════════════════════════════════════════════

std::string ProjectPanel::GetMinimumBrowsePath() const
{
    if (!m_rootPath.empty() && m_navHasSubfolders && !m_preferredNavPath.empty())
        return FilesystemPathKey(m_preferredNavPath);
    return FilesystemPathKey(m_rootPath);
}

bool ProjectPanel::CanNavigateUpFromCurrent() const
{
    return m_canNavigateUp;
}

int ProjectPanel::GetPathDepthFromRoot(const std::string &path) const
{
    if (m_rootPath.empty() || path.empty())
        return 0;

    std::string relative;
    if (!infernux::TryMakeRelativeFilesystemPath(path, m_rootPath, relative, true))
        return -1;
    if (relative == ".")
        return 0;

    int depth = 0;
    for (const auto &part : infernux::ToFsPath(relative)) {
        const std::string name = infernux::FromFsPath(part);
        if (name.empty() || name == ".")
            continue;
        ++depth;
    }
    return depth;
}

void ProjectPanel::ClampNavigationPath()
{
    if (m_rootPath.empty() || m_currentPath.empty()) {
        UpdateNavigationCache();
        return;
    }

    if (!IsFilesystemPathWithin(m_currentPath, m_rootPath)) {
        m_currentPath = (m_navHasSubfolders && !m_preferredNavPath.empty()) ? m_preferredNavPath : m_rootPath;
        UpdateNavigationCache();
        return;
    }

    UpdateNavigationCache();
}

void ProjectPanel::UpdateNavigationCache()
{
    if (m_rootPath.empty() || m_currentPath.empty()) {
        m_currentPathKey.clear();
        m_canNavigateUp = false;
        return;
    }
    const std::string current = FilesystemPathKey(m_currentPath);
    m_currentPathKey = current;
    std::string floor = GetMinimumBrowsePath();
    // Navigation covers the whole worktree, while Up stops at the current
    // top-level branch. Assets therefore remains its own floor; a generated
    // resource under Library can still climb back to Library without exposing
    // paths above the project or unexpectedly jumping into Assets.
    if (floor.empty() || !IsFilesystemPathWithin(current, floor)) {
        floor = FilesystemPathKey(m_rootPath);
        std::string relative;
        if (infernux::TryMakeRelativeFilesystemPath(m_currentPath, m_rootPath, relative, true) && relative != ".") {
            for (const auto &part : infernux::ToFsPath(relative)) {
                const std::string name = infernux::FromFsPath(part);
                if (name.empty() || name == ".")
                    continue;
                floor = FilesystemPathKey(infernux::FromFsPath(infernux::ToFsPath(m_rootPath) / part));
                break;
            }
        }
    }
    m_canNavigateUp = IsFilesystemPathWithin(current, floor) && current != floor;
}

void ProjectPanel::AssignCurrentPath(const std::string &path)
{
    m_currentPath = path;
    ClampNavigationPath();
}

uint64_t ProjectPanel::GetMtimeNs(const std::string &path)
{
    std::error_code ec;
    auto ftime = fs::last_write_time(fs::u8path(path), ec);
    if (ec)
        return 0;
    // Store raw bit pattern as uint64_t.  On MSVC, file_clock ns since epoch
    // can exceed INT64_MAX; we only need the value for change-detection, not
    // as a signed timestamp, so reinterpret the bits.
    const auto rawNs = std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
    uint64_t bits;
    std::memcpy(&bits, &rawNs, sizeof(bits));
    return bits;
}

// ════════════════════════════════════════════════════════════════════
// Construction
// ════════════════════════════════════════════════════════════════════

ProjectPanel::ProjectPanel() : EditorPanel("Project", "project")
{
}

std::unordered_map<std::string, double> ProjectPanel::ConsumeSubTimings()
{
    std::unordered_map<std::string, double> result{
        {"breadcrumb", m_subBreadcrumb},
        {"fileGrid", m_subFileGrid},
        {"folderTree", m_subFolderTree},
        {"gridContext", m_subGridContext},
        {"gridData", m_subGridData},
        {"gridItems", m_subGridItems},
        {"gridTail", m_subGridTail},
        {"preIcons", m_subPreIcons},
        {"preOther", m_subPreOther},
        {"prePreview", m_subPrePreview},
        {"tail", m_subTail},
        {"dirSnapshotBuilds", static_cast<double>(m_dirSnapshotBuilds)},
        {"folderTreeRebuilds", static_cast<double>(m_folderTreeRebuilds)},
        {"projectItemsRebuilds", static_cast<double>(m_projectItemsRebuilds)},
        {"previewScheduleAttempts", static_cast<double>(m_previewScheduleAttempts)},
        {"folderRowsSubmitted", static_cast<double>(m_folderRowsSubmitted)},
        {"folderRowsVisible", static_cast<double>(m_folderRowsVisible)},
        {"gridItemsSubmitted", static_cast<double>(m_gridItemsSubmitted)},
        {"gridItemsVisible", static_cast<double>(m_gridItemsVisible)},
    };
    m_subPreIcons = m_subPrePreview = m_subPreOther = 0.0;
    m_subBreadcrumb = m_subFolderTree = m_subFileGrid = m_subTail = 0.0;
    m_subGridContext = m_subGridData = m_subGridItems = m_subGridTail = 0.0;
    m_dirSnapshotBuilds = 0;
    m_folderTreeRebuilds = 0;
    m_projectItemsRebuilds = 0;
    m_previewScheduleAttempts = 0;
    m_folderRowsSubmitted = 0;
    m_folderRowsVisible = 0;
    m_gridItemsSubmitted = 0;
    m_gridItemsVisible = 0;
    return result;
}

// ════════════════════════════════════════════════════════════════════
// Translation helper
// ════════════════════════════════════════════════════════════════════

const std::string &ProjectPanel::Tr(const std::string &key)
{
    auto it = m_trCache.find(key);
    if (it != m_trCache.end())
        return it->second;
    if (translate)
        m_trCache[key] = translate(key);
    else
        m_trCache[key] = key;
    return m_trCache[key];
}

// ════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════

void ProjectPanel::SetRootPath(const std::string &path)
{
    m_rootPath = path;
    m_preferredNavPath = path;
    m_navHasSubfolders = false;
    m_searchIndexGeneration = UINT64_MAX;
    m_searchIndexRoot.clear();
    m_searchIndex.reset();
    ResetAsyncSearch();
    m_folderTreeProjection.Clear();
    m_folderTreeProjection.SetExpanded(path, true);
    InvalidateDirCache();

    std::error_code ec;
    fs::path assetsPath = fs::u8path(path) / "Assets";
    if (fs::is_directory(assetsPath, ec)) {
        m_preferredNavPath = infernux::FromFsPath(assetsPath);
        m_folderTreeProjection.SetExpanded(m_preferredNavPath, true);
        m_navHasSubfolders = true;
        m_currentPath = m_preferredNavPath;
        UpdateNavigationCache();
        return;
    }

    if (fs::is_directory(fs::u8path(path), ec)) {
        for (const auto &entry : fs::directory_iterator(fs::u8path(path), ec)) {
            if (ec)
                break;
            if (!entry.is_directory(ec))
                continue;
            m_navHasSubfolders = true;
            m_preferredNavPath = infernux::FromFsPath(entry.path());
            break;
        }
    }

    m_currentPath = m_navHasSubfolders ? m_preferredNavPath : path;
    UpdateNavigationCache();
}

void ProjectPanel::SetEngine(Infernux *engine)
{
    m_engine = engine;
}

void ProjectPanel::SetRenderer(InxRenderer *renderer)
{
    if (m_renderer == renderer)
        return;
    m_renderer = renderer;
    m_typeIconCache.clear();
    m_pendingTypeIconIds.clear();
    m_typeIconsLoaded = false;
}
void ProjectPanel::SetAssetDatabase(AssetDatabase *adb)
{
    if (m_assetDatabase == adb)
        return;
    m_assetDatabase = adb;
    m_searchIndexGeneration = UINT64_MAX;
    m_searchIndex.reset();
    ResetAsyncSearch();
    InvalidateDirCache();
}
void ProjectPanel::SetIconsDirectory(const std::string &dir)
{
    if (m_iconsDir == dir && m_typeIconsLoaded)
        return;
    m_iconsDir = dir;
    m_typeIconCache.clear();
    m_pendingTypeIconIds.clear();
    m_typeIconsLoaded = false;
}

bool ProjectPanel::CanNavigateToPath(const std::string &path) const
{
    std::error_code ec;
    if (path.empty() || !fs::is_directory(fs::u8path(path), ec))
        return false;
    if (!m_rootPath.empty() && !IsFilesystemPathWithin(path, m_rootPath))
        return false;
    return true;
}

bool ProjectPanel::SetCurrentPath(const std::string &path)
{
    if (!CanNavigateToPath(path))
        return false;
    AssignCurrentPath(path);
    return FilesystemPathKey(m_currentPath) == FilesystemPathKey(path);
}

std::vector<std::string> ProjectPanel::GetFolderExpandedPaths() const
{
    std::vector<std::string> paths(m_folderTreeProjection.ExpandedIds().begin(),
                                   m_folderTreeProjection.ExpandedIds().end());
    std::sort(paths.begin(), paths.end());
    return paths;
}

void ProjectPanel::SetFolderExpandedPaths(const std::vector<std::string> &paths)
{
    m_folderTreeProjection.ReplaceExpanded(std::unordered_set<std::string>(paths.begin(), paths.end()));
}

std::vector<std::string> ProjectPanel::GetModelExpandedPaths() const
{
    std::vector<std::string> paths(m_modelTreeProjection.ExpandedIds().begin(),
                                   m_modelTreeProjection.ExpandedIds().end());
    std::sort(paths.begin(), paths.end());
    return paths;
}

void ProjectPanel::SetModelExpandedPaths(const std::vector<std::string> &paths)
{
    if (m_modelTreeProjection.ReplaceExpanded(std::unordered_set<std::string>(paths.begin(), paths.end())))
        m_pendingAugmentedCacheInvalidation = true;
}

void ProjectPanel::ClearSelection(bool notify)
{
    if (!m_selectedFile.empty() || !m_selectedFiles.empty()) {
        m_selectedFile.clear();
        m_selectedFiles.clear();
        m_selectedSet.clear();
        if (notify)
            NotifySelectionChanged();
    }
}

void ProjectPanel::SetSelectedFile(const std::string &path, bool notify)
{
    if (path.empty()) {
        ClearSelection(notify);
        return;
    }
    SetSelectedFiles({path}, path, notify);
}

void ProjectPanel::SetSelectedFiles(const std::vector<std::string> &paths, const std::string &primary, bool notify)
{
    std::vector<std::string> selected;
    std::unordered_set<std::string> keys;
    selected.reserve(paths.size());
    for (const auto &path : paths) {
        const std::string key = AssetSelectionPathKey(path);
        const std::string backingPath = ResolveRealAssetPath(path);
        std::error_code ec;
        if (path.empty() || key.empty() || keys.find(key) != keys.end() || !fs::exists(fs::u8path(backingPath), ec))
            continue;
        // FileManager can reveal generated project resources such as imported
        // built-in shaders under Library.  Keep selection inside the project
        // worktree, but do not confuse that boundary with the Assets-only
        // authoring picker policy.
        if (!m_rootPath.empty() && !IsFilesystemPathWithin(backingPath, m_rootPath))
            continue;
        keys.insert(key);
        selected.push_back(path);
    }
    if (selected.empty()) {
        ClearSelection(notify);
        return;
    }

    auto primaryIt = std::find_if(selected.begin(), selected.end(), [&primary](const std::string &path) {
        return !primary.empty() && AssetSelectionPathKey(path) == AssetSelectionPathKey(primary);
    });
    m_selectedFile = primaryIt != selected.end() ? *primaryIt : selected.back();
    m_selectedFiles = std::move(selected);
    m_selectedSet = std::move(keys);

    if (notify)
        NotifySelectionChanged();
}

void ProjectPanel::InvalidateMaterialThumbnail(const std::string &filePath)
{
    if (filePath.empty())
        return;
    auto normTarget = FilesystemPathKey(filePath);

    std::vector<std::string> mtimeToRemove;
    for (auto &[path, _] : m_materialMtimeCache) {
        if (FilesystemPathKey(path) == normTarget)
            mtimeToRemove.push_back(path);
    }
    for (auto &path : mtimeToRemove)
        m_materialMtimeCache.erase(path);

    // A material can be edited in memory before its file timestamp advances.
    // Drop the passive Project result so the next visible frame adopts the
    // current published texture from the shared preview state.
    for (auto it = m_materialPreviewResults.begin(); it != m_materialPreviewResults.end();) {
        const std::string resourcePath = it->first.rfind("mat|", 0) == 0 ? it->first.substr(4) : it->first;
        if (FilesystemPathKey(ResolveRealAssetPath(resourcePath)) == normTarget)
            it = m_materialPreviewResults.erase(it);
        else
            ++it;
    }
}

void ProjectPanel::InvalidateTextureThumbnail(const std::string &filePath)
{
    if (filePath.empty())
        return;
    auto normTarget = FilesystemPathKey(filePath);

    // The live ImGui texture may keep its resource key while its dimensions
    // change after a reimport. Drop the dimension cache before the next draw;
    // preview request scheduling remains owned by the existing generation path.
    m_texturePreviewSizes.clear();

    std::vector<std::string> mtimeToRemove;
    for (auto &[path, _] : m_textureMtimeCache) {
        if (FilesystemPathKey(path) == normTarget)
            mtimeToRemove.push_back(path);
    }
    for (auto &path : mtimeToRemove)
        m_textureMtimeCache.erase(path);
}

// ════════════════════════════════════════════════════════════════════
// Notification helpers
// ════════════════════════════════════════════════════════════════════

void ProjectPanel::NotifySelectionChanged()
{
    PublishSelectionIntent(m_selectedFiles, m_selectedFile);
}

void ProjectPanel::PublishSelectionIntent(const std::vector<std::string> &paths, const std::string &primary) const
{
    std::vector<std::string> selectedPaths;
    selectedPaths.reserve(paths.size());
    for (const auto &path : paths)
        selectedPaths.push_back(SelectionPathForInspector(path));

    const std::string primaryPath = primary.empty() ? "" : SelectionPathForInspector(primary);
    if (onSelectionChanged)
        onSelectionChanged(selectedPaths, primaryPath);
}

std::vector<std::string> ProjectPanel::GetSelectedPaths() const
{
    std::vector<std::string> result;
    std::error_code ec;
    std::unordered_set<std::string> seen;
    for (auto &p : m_selectedFiles) {
        if (p.empty())
            continue;
        std::string real = ResolveRealAssetPath(p);
        if (real.empty())
            continue;
        if (!fs::exists(fs::u8path(real), ec))
            continue;
        if (seen.insert(real).second)
            result.push_back(real);
    }
    if (result.empty() && !m_selectedFile.empty()) {
        std::string real = ResolveRealAssetPath(m_selectedFile);
        if (!real.empty() && fs::exists(fs::u8path(real), ec))
            result.push_back(real);
    }
    return result;
}

// ════════════════════════════════════════════════════════════════════
// Directory snapshot cache
// ════════════════════════════════════════════════════════════════════

void ProjectPanel::InvalidateDirCache()
{
    // Always defer. AssetManager.move/import calls this from Python while the
    // file grid may still be iterating a DirSnapshot / items vector.
    m_pendingCacheInvalidation = true;
}

void ProjectPanel::ClearDirCachesNow()
{
    m_dirCache.clear();
    m_dirTreeMetaCache.clear();
    m_augmentedCache.clear();
    m_labelCache.clear();
    m_prefabTypeCache.clear();
    m_texturePreviewContracts.clear();
    m_texturePreviewRequests.clear();
    m_materialPreviewResults.clear();
    m_modelPreviewRequests.clear();
    m_texturePreviewSizes.clear();
    m_projectItemsCachePath.clear();
    m_projectItemsCacheSource = ProjectItemsCacheSource::None;
    m_projectItemsCacheDirectoryRevision = 0;
    m_projectItemsCacheProjectionRevision = UINT64_MAX;
    m_projectItemsCacheSnapshotMtime = 0;
    ++m_directoryRevision;
}

ProjectPanel::DirSnapshot *ProjectPanel::GetDirSnapshot(const std::string &path)
{
    if (path.empty())
        return nullptr;

    const auto catalog = m_assetDatabase ? m_assetDatabase->GetCatalogSnapshot() : nullptr;
    const uint64_t assetGeneration = catalog ? catalog->GetGeneration() : 0;

    // File changes are generation-driven. TTL validation is only for directory nodes.
    auto it = m_dirCache.find(path);
    if (it != m_dirCache.end()) {
        if (it->second.assetGeneration == assetGeneration) {
            // AssetDatabase and the Editor file watcher both invalidate this
            // cache on mutations. Avoid polling directory mtimes from the UI
            // thread when that event-driven source of truth is available.
            if (catalog || (m_frameTimeNow - it->second.lastValidatedAt) < DIR_CACHE_TTL)
                return &it->second;
        }
        uint64_t mtimeNs = GetMtimeNs(path);
        it->second.lastValidatedAt = m_frameTimeNow;
        if (it->second.assetGeneration == assetGeneration && it->second.mtimeNs == mtimeNs)
            return &it->second;
    }

    std::error_code ec;
    if (!fs::is_directory(fs::u8path(path), ec))
        return nullptr;

    uint64_t mtimeNs = GetMtimeNs(path);

    DirSnapshot snap;
    snap.mtimeNs = mtimeNs;
    snap.assetGeneration = assetGeneration;
    snap.lastValidatedAt = m_frameTimeNow;

    for (auto &entry : fs::directory_iterator(fs::u8path(path), ec)) {
        if (ec)
            break;
        auto name = infernux::FromFsPath(entry.path().filename());
        if (!ShouldShow(name))
            continue;

        bool isDir = entry.is_directory(ec);
        if (ec) {
            ec.clear();
            continue;
        }

        FileItem item;
        item.name = std::move(name);
        item.path = infernux::FromFsPath(entry.path());

        if (isDir) {
            item.type = FileItem::Dir;
            snap.dirs.push_back(std::move(item));
        } else if (!catalog) {
            item.type = FileItem::File;
            item.ext = asset_formats::SourceExtension(item.path);

            if (IsImageExt(item.ext) || IsMaterialExt(item.ext)) {
                auto ftime = entry.last_write_time(ec);
                if (!ec) {
                    const auto rawNs =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
                    std::memcpy(&item.mtimeNs, &rawNs, sizeof(item.mtimeNs));
                }
            }
            snap.files.push_back(std::move(item));
        }
    }

    if (catalog) {
        const auto &assets = catalog->GetDirectory(FilesystemPathKey(path));
        snap.files.reserve(assets.size());
        for (const auto &asset : assets) {
            if (!ShouldShow(asset.name))
                continue;
            FileItem item;
            item.type = FileItem::File;
            item.name = asset.name;
            item.path = asset.path;
            item.resourceType = asset.resourceType;
            item.importFailed = !asset.importError.empty();
            item.ext = asset_formats::SourceExtension(asset.path);
            std::memcpy(&item.mtimeNs, &asset.source.modifiedNs, sizeof(item.mtimeNs));
            snap.files.push_back(std::move(item));
        }
    }

    // Sort: ASCII case-insensitive; leave UTF-8 bytes unchanged outside ASCII letters.
    auto cmpName = [](const FileItem &a, const FileItem &b) {
        auto asciiLowerCopy = [](std::string s) {
            for (auto &c : s) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (uc >= 'A' && uc <= 'Z')
                    c = static_cast<char>(uc + 32);
            }
            return s;
        };
        return asciiLowerCopy(a.name) < asciiLowerCopy(b.name);
    };
    std::sort(snap.dirs.begin(), snap.dirs.end(), cmpName);
    std::sort(snap.files.begin(), snap.files.end(), cmpName);

    snap.items.reserve(snap.dirs.size() + snap.files.size());
    snap.items.insert(snap.items.end(), snap.dirs.begin(), snap.dirs.end());
    snap.items.insert(snap.items.end(), snap.files.begin(), snap.files.end());
    for (auto &item : snap.items)
        item.selectionKey = AssetSelectionPathKey(item.path);
    for (const auto &file : snap.files) {
        if (IsModelExt(file.ext))
            snap.modelPaths.push_back(file.path);
    }

    // Update tree meta
    m_dirTreeMetaCache[path] = {!snap.dirs.empty()};

    auto &stored = m_dirCache[path] = std::move(snap);
    ++m_dirSnapshotBuilds;
    return &stored;
}

ProjectPanel::DirTreeMeta *ProjectPanel::GetDirTreeMeta(const std::string &path)
{
    if (path.empty())
        return nullptr;

    auto it = m_dirTreeMetaCache.find(path);
    if (it != m_dirTreeMetaCache.end())
        return &it->second;

    std::error_code ec;
    bool hasSubdirs = false;
    for (auto &entry : fs::directory_iterator(fs::u8path(path), ec)) {
        if (ec)
            break;
        auto name = infernux::FromFsPath(entry.path().filename());
        if (!ShouldShow(name))
            continue;
        if (entry.is_directory(ec) && !ec) {
            hasSubdirs = true;
            break;
        }
        ec.clear();
    }

    auto &meta = m_dirTreeMetaCache[path];
    meta.hasSubdirs = hasSubdirs;
    return &meta;
}

namespace
{
std::string GetOptionalMetaString(const infernux::InxResourceMeta &meta, const std::string &key)
{
    return meta.HasKey(key) ? meta.GetStringData(key) : std::string{};
}
} // namespace

void ProjectPanel::AppendModelSubAssets(std::vector<FileItem> &out, AssetDatabase *adb, const FileItem &modelItem)
{
    if (modelItem.importFailed)
        return;
    const std::string &modelPath = modelItem.path;
    std::shared_ptr<const infernux::InxResourceMeta> meta;
    if (adb)
        meta = adb->GetMetaByPath(modelPath);
    if (!meta)
        return;

    const uint64_t childMtime = modelItem.mtimeNs;

    const auto textureManifest = GetOptionalMetaString(*meta, "model_textures");
    if (!textureManifest.empty()) {
        for (const auto &entry : nlohmann::json::parse(textureManifest)) {
            FileItem sub{};
            sub.type = FileItem::SubTexture;
            sub.name = entry.at("name").get<std::string>();
            sub.path = modelPath + "::subtex:" + entry.at("guid").get<std::string>();
            sub.ext = ".png";
            sub.parentPath = modelPath;
            sub.mtimeNs = childMtime;
            out.push_back(std::move(sub));
        }
    }

    const auto meshManifest = GetOptionalMetaString(*meta, "model_meshes");
    if (!meshManifest.empty()) {
        for (const auto &entry : nlohmann::json::parse(meshManifest)) {
            FileItem sub{};
            sub.type = FileItem::SubMesh;
            sub.name = entry.at("name").get<std::string>();
            sub.path = infernux::MakeModelMeshReference(modelPath, entry.at("path").get<std::vector<std::string>>());
            sub.ext = ".inxmesh";
            sub.parentPath = modelPath;
            sub.mtimeNs = childMtime;
            out.push_back(std::move(sub));
        }
    }

    // ── Materials (material slots) ────────────────────────────────────
    const bool importMaterials = GetOptionalMetaString(*meta, "material_import_mode") != "none";
    std::vector<std::string> matNames = SplitCommaList(GetOptionalMetaString(*meta, "material_slots"));
    const int matCount = meta->HasKey("material_slot_count") ? meta->GetIntData("material_slot_count") : -1;
    if (matNames.empty() && matCount > 0) {
        matNames.reserve(static_cast<size_t>(matCount));
        for (int i = 0; i < matCount; ++i)
            matNames.push_back("Material_" + std::to_string(i));
    }

    if (importMaterials && !matNames.empty()) {
        for (int i = 0; i < static_cast<int>(matNames.size()); ++i) {
            FileItem sub{};
            sub.type = FileItem::SubMaterial;
            sub.name = matNames[static_cast<size_t>(i)];
            sub.path = MakeSubAssetVirtualPath(modelPath, kSubMatToken, i);
            sub.ext = ".mat";
            sub.parentPath = modelPath;
            sub.mtimeNs = childMtime;
            sub.slotIndex = i;
            out.push_back(std::move(sub));
        }
    } else if (importMaterials) {
        FileItem sub{};
        sub.type = FileItem::SubMaterial;
        sub.name = "(No materials in meta — reimport model)";
        sub.path = MakeSubAssetVirtualPath(modelPath, kSubMatToken, -1);
        sub.ext = ".mat";
        sub.parentPath = modelPath;
        sub.mtimeNs = childMtime;
        sub.slotIndex = -1;
        out.push_back(std::move(sub));
    }

    // Embedded takes use the model path as their editor identity. Asset GUIDs
    // remain persistence identities, but they are not filesystem paths and
    // must never be fed back through Project selection/path projection.
    const std::string &animVirtualBase = modelPath;
    if (meta->HasKey("model_animations")) {
        const auto animations = nlohmann::json::parse(GetOptionalMetaString(*meta, "model_animations"));
        for (size_t i = 0; i < animations.size(); ++i) {
            const auto &animation = animations[i];
            FileItem sub{};
            sub.type = FileItem::SubMesh;
            sub.name = animation.at("name").get<std::string>() + ".animclip3d";
            sub.path = animVirtualBase + kSubAnimToken + animation.at("id").get<std::string>();
            sub.ext = ".animclip3d";
            sub.parentPath = modelPath;
            sub.mtimeNs = childMtime;
            sub.slotIndex = static_cast<int>(i);
            out.push_back(std::move(sub));
        }
    }
}

std::vector<ProjectPanel::FileItem> *ProjectPanel::GetProjectItems(const std::string &path, DirSnapshot *snapshot)
{
    if (!snapshot)
        snapshot = GetDirSnapshot(path);
    if (!snapshot)
        return nullptr;

    const uint64_t projectionRevision = m_modelTreeProjection.Revision();
    if (m_projectItemsCacheSource != ProjectItemsCacheSource::None && m_projectItemsCachePath == path &&
        m_projectItemsCacheDirectoryRevision == m_directoryRevision &&
        m_projectItemsCacheProjectionRevision == projectionRevision &&
        m_projectItemsCacheSnapshotMtime == snapshot->mtimeNs) {
        if (m_projectItemsCacheSource == ProjectItemsCacheSource::Snapshot)
            return &snapshot->items;
        if (auto cached = m_augmentedCache.find(path); cached != m_augmentedCache.end())
            return &cached->second.items;
    }

    ++m_projectItemsRebuilds;
    m_projectItemsCachePath = path;
    m_projectItemsCacheDirectoryRevision = m_directoryRevision;
    m_projectItemsCacheProjectionRevision = projectionRevision;
    m_projectItemsCacheSnapshotMtime = snapshot->mtimeNs;

    if (m_modelTreeProjection.Empty()) {
        m_projectItemsCacheSource = ProjectItemsCacheSource::Snapshot;
        return &snapshot->items;
    }

    // Check if any expanded models in current items
    std::vector<std::string> expandedPaths;
    expandedPaths.reserve(snapshot->modelPaths.size());
    for (const auto &modelPath : snapshot->modelPaths) {
        if (m_modelTreeProjection.IsExpanded(modelPath))
            expandedPaths.push_back(modelPath);
    }
    if (expandedPaths.empty()) {
        m_projectItemsCacheSource = ProjectItemsCacheSource::Snapshot;
        return &snapshot->items;
    }

    auto cacheIt = m_augmentedCache.find(path);
    if (cacheIt != m_augmentedCache.end() && cacheIt->second.mtimeNs == snapshot->mtimeNs &&
        cacheIt->second.expandedPaths == expandedPaths) {
        m_projectItemsCacheSource = ProjectItemsCacheSource::Augmented;
        return &cacheIt->second.items;
    }

    auto &cached = m_augmentedCache[path];
    cached.mtimeNs = snapshot->mtimeNs;
    cached.expandedPaths = expandedPaths;
    cached.items.clear();
    cached.items.reserve(snapshot->items.size() + 8);

    std::unordered_set<std::string> expandedSet(expandedPaths.begin(), expandedPaths.end());
    for (const auto &item : snapshot->items) {
        cached.items.push_back(item);
        if (item.type == FileItem::File && IsModelExt(item.ext) && expandedSet.count(item.path) > 0)
            AppendModelSubAssets(cached.items, m_assetDatabase, item);
    }
    for (auto &item : cached.items) {
        if (item.selectionKey.empty())
            item.selectionKey = AssetSelectionPathKey(item.path);
    }
    m_projectItemsCacheSource = ProjectItemsCacheSource::Augmented;
    return &cached.items;
}

// ════════════════════════════════════════════════════════════════════
// Thumbnail system
// ════════════════════════════════════════════════════════════════════

uint64_t ProjectPanel::GetMaterialMtimeNs(const std::string &filePath)
{
    if (filePath.empty())
        return 0;

    double now = m_frameTimeNow;

    auto it = m_materialMtimeCache.find(filePath);
    if (it != m_materialMtimeCache.end() && (now - it->second.second) < 1.0)
        return it->second.first;

    std::string diskPath = filePath;
    const auto subPos = filePath.find(kSubMatToken);
    if (subPos != std::string::npos)
        diskPath = filePath.substr(0, subPos);

    std::error_code ec;
    if (!fs::exists(fs::u8path(diskPath), ec))
        return 0;

    uint64_t mtimeNs = GetMtimeNs(diskPath);
    m_materialMtimeCache[filePath] = {mtimeNs, now};
    return mtimeNs;
}

uint64_t ProjectPanel::GetTextureMtimeNs(const std::string &filePath)
{
    if (filePath.empty())
        return 0;

    double now = m_frameTimeNow;

    auto it = m_textureMtimeCache.find(filePath);
    if (it != m_textureMtimeCache.end() && (now - it->second.second) < 1.0)
        return it->second.first;

    std::error_code ec;
    if (!fs::exists(fs::u8path(filePath), ec))
        return 0;

    uint64_t imageMtime = GetMtimeNs(filePath);

    // Also watch the .meta file so that import setting changes (filter_mode, max_size, srgb…)
    // invalidate the cached thumbnail.
    uint64_t metaMtime = 0;
    std::string metaPath = InxResourceMeta::GetMetaFilePath(filePath);
    if (!metaPath.empty() && fs::exists(fs::u8path(metaPath), ec))
        metaMtime = GetMtimeNs(metaPath);

    // Combine both mtimes into a single fingerprint that changes when either changes.
    uint64_t combined = imageMtime ^ (metaMtime * UINT64_C(2654435761));
    m_textureMtimeCache[filePath] = {combined, now};
    return combined;
}

uint64_t ProjectPanel::GetThumbnail(const std::string &filePath, uint64_t cachedMtimeNs)
{
    if (filePath.empty() || !m_engine)
        return 0;

    uint64_t texMtime = cachedMtimeNs;
    // The directory catalog carries the source fingerprint, while the
    // throttled mtime cache also includes the sidecar.  Use the latter as the
    // contract key so an external import-setting edit invalidates immediately
    // after the existing one-second filesystem validation window.
    const uint64_t observedStamp = GetTextureMtimeNs(filePath);
    if (observedStamp != 0)
        texMtime = observedStamp;
    if (texMtime == 0)
        return 0;

    const uint64_t catalogGeneration = m_assetDatabase ? m_assetDatabase->GetQueryGeneration() : 0;
    auto &contract = m_texturePreviewContracts[filePath];
    if (contract.catalogGeneration != catalogGeneration || contract.contentStamp != texMtime) {
        contract = TexturePreviewContract{};
        contract.catalogGeneration = catalogGeneration;
        contract.contentStamp = texMtime;

        // Read the complete preview-affecting import contract from .meta only
        // when its directory/asset revision or content fingerprint changed.
        if (m_assetDatabase) {
            const auto meta = m_assetDatabase->GetMetaByPath(filePath);
            if (meta) {
                if (meta->HasKey("filter_mode")) {
                    std::string fm = meta->GetDataAs<std::string>("filter_mode");
                    contract.nearest = (fm == "point" || fm == "nearest");
                }
                if (meta->HasKey("srgb"))
                    contract.srgb = meta->GetDataAs<bool>("srgb");
                if (meta->HasKey("max_size"))
                    contract.maxSize = meta->GetDataAs<int>("max_size");
                if (meta->HasKey("texture_format"))
                    contract.textureFormat = meta->GetDataAs<std::string>("texture_format");
                if (meta->HasKey("texture_type"))
                    contract.textureType = meta->GetDataAs<std::string>("texture_type");
            }
        }
    }

    const bool nearest = contract.nearest;
    const bool srgb = contract.srgb;
    const int maxSize = contract.maxSize;
    const std::string &textureFormat = contract.textureFormat;
    const std::string &textureType = contract.textureType;
    const std::string resourceKey = std::string("tex|") + filePath;
    const uint64_t readyTexture = m_engine->GetTexturePreviewTextureId(resourceKey);
    uint64_t fingerprint = texMtime;
    fingerprint ^= nearest ? UINT64_C(0x9e3779b97f4a7c15) : 0;
    fingerprint ^= srgb ? UINT64_C(0xc2b2ae3d27d4eb4f) : 0;
    fingerprint ^= std::hash<std::string>{}(textureFormat) + UINT64_C(0x517cc1b727220a95);
    fingerprint ^= std::hash<std::string>{}(textureType) + UINT64_C(0x6eed0e9da4d94a4f);
    fingerprint ^= std::hash<int>{}(maxSize);
    auto &request = m_texturePreviewRequests[resourceKey];
    if (readyTexture != 0 && request.fingerprint == fingerprint)
        return readyTexture;
    request.fingerprint = fingerprint;
    ++m_previewScheduleAttempts;
    // pump=false: PreRender already pumped once this frame.
    auto [texId, w, h] = m_engine->QueryOrScheduleTexturePreview(resourceKey, filePath, texMtime, nearest, srgb,
                                                                 maxSize, textureFormat, textureType, false, false);
    return texId;
}

uint64_t ProjectPanel::GetMaterialThumbnail(const std::string &filePath, uint64_t cachedMtimeNs)
{
    if (filePath.empty() || !m_engine)
        return 0;

    const std::string resourceKey = std::string("mat|") + filePath;
    uint64_t mtimeNs = cachedMtimeNs != 0 ? cachedMtimeNs : GetMaterialMtimeNs(filePath);
    if (mtimeNs == 0) {
        // Transient stat failure (e.g. during an atomic .mat save: tmp + rename
        // briefly leaves the file missing). Keep showing the last-rendered
        // preview instead of flickering to the placeholder icon, and don't
        // reschedule until the file resolves again.
        return m_engine->GetMaterialPreviewTextureId(resourceKey);
    }

    auto &result = m_materialPreviewResults[resourceKey];
    const uint64_t publishedTexture = m_engine->GetMaterialPreviewTextureId(resourceKey);
    const bool previewReady = publishedTexture != 0 && m_engine->IsMaterialPreviewReady(resourceKey);
    if (result.fingerprint == mtimeNs && publishedTexture == result.textureId) {
        // Stable ready state: stay on the read-only lookup path and avoid
        // re-entering QueryOrScheduleMaterialPreview on every UI build.
        if (previewReady)
            return publishedTexture;
    }
    if (result.fingerprint == mtimeNs && previewReady && publishedTexture != 0 &&
        publishedTexture != result.textureId) {
        // Inspector authoring may publish a new live texture without changing
        // the disk mtime. Adopt it immediately without scheduling a duplicate.
        result.textureId = publishedTexture;
        return publishedTexture;
    }

    // Material authoring can publish an in-memory JSON generation before the
    // asynchronous file mtime changes. Always enter the engine's existing
    // generation/in-flight deduplication path so Project and Prefab previews
    // observe that revision immediately.
    const uint64_t textureId = m_engine->QueryOrScheduleMaterialPreview(resourceKey, filePath, "", mtimeNs);
    result.fingerprint = mtimeNs;
    result.textureId = textureId;
    ++m_previewScheduleAttempts;
    return textureId;
}

uint64_t ProjectPanel::GetEmbeddedMaterialThumbnail(const FileItem &item)
{
    if (item.path.empty() || item.slotIndex < 0 || !m_engine)
        return 0;

    // Derive embedded material preview stamps from the parent model's mtime.
    // The directory snapshot has no model timestamp, so stat the model using
    // GetMaterialMtimeNs resolves the model from the sub-asset path and caches the stat.
    uint64_t stamp = GetMaterialMtimeNs(item.path);
    if (stamp == 0)
        return 0; // parent model file missing/unreadable

    const std::string resourceKey = std::string("mat|") + item.path;
    auto &result = m_materialPreviewResults[resourceKey];
    const uint64_t publishedTexture = m_engine->GetMaterialPreviewTextureId(resourceKey);
    const bool previewReady = publishedTexture != 0 && m_engine->IsMaterialPreviewReady(resourceKey);
    if (result.fingerprint == stamp && publishedTexture == result.textureId) {
        if (previewReady)
            return publishedTexture;
    }
    if (result.fingerprint == stamp && previewReady && publishedTexture != 0 && publishedTexture != result.textureId) {
        result.textureId = publishedTexture;
        return publishedTexture;
    }
    // The shared preview state owns generation and pending-request coalescing.
    // Do not add a UI-frame throttle here: embedded/material authoring may
    // advance independently of the backing file timestamp.
    const uint64_t textureId = m_engine->QueryOrScheduleMaterialPreview(resourceKey, item.path, "", stamp);
    result.fingerprint = stamp;
    result.textureId = textureId;
    ++m_previewScheduleAttempts;
    return textureId;
}

uint64_t ProjectPanel::GetModelThumbnail(const std::string &filePath)
{
    if (filePath.empty() || !m_engine)
        return 0;

    // Project and Inspector read one native publication revision. Material
    // and texture edits invalidate both consumers even when geometry is fixed.
    const auto revision = m_engine->GetPreviewDependencyRevision(filePath);
    if (revision == 0)
        return 0;

    const std::string resourceKey = std::string("mesh|") + filePath;
    const uint64_t readyTexture = m_engine->GetMeshPreviewTextureId(resourceKey);
    auto &request = m_modelPreviewRequests[resourceKey];
    if (readyTexture != 0 && request.fingerprint == revision)
        return readyTexture;
    request.fingerprint = revision;
    ++m_previewScheduleAttempts;
    return m_engine->QueryOrScheduleMeshPreview(resourceKey, filePath);
}

bool ProjectPanel::IsUiPrefabFile(const std::string &filePath, uint64_t cachedMtimeNs)
{
    if (filePath.empty())
        return false;

    uint64_t mtimeNs = cachedMtimeNs != 0 ? cachedMtimeNs : GetMtimeNs(filePath);
    auto cached = m_prefabTypeCache.find(filePath);
    if (cached != m_prefabTypeCache.end() && cached->second.mtimeNs == mtimeNs)
        return cached->second.isUi;

    std::string rawPrefab;
    if (!ReadFileText(filePath, rawPrefab))
        return false;

    nlohmann::json prefabJson = nlohmann::json::parse(rawPrefab, nullptr, false);
    if (prefabJson.is_discarded())
        return false;

    auto rootIt = prefabJson.find("root_object");
    if (rootIt == prefabJson.end() || !rootIt->is_object())
        return false;

    bool hasUi = false;
    bool hasSceneMesh = false;

    const auto isUiComponent = [](const std::string &type) {
        return type == "UICanvas" || type == "UIText" || type == "UIButton" || type == "UIImage" ||
               type == "InxUIComponent" || type == "InxUIScreenComponent" || type == "InxUISelectable";
    };
    const auto isSceneMeshComponent = [](const std::string &type) {
        return type == "MeshRenderer" || type == "SkinnedMeshRenderer" || type == "SpriteRenderer" ||
               type == "LineRenderer";
    };

    std::function<void(const nlohmann::json &)> walk = [&](const nlohmann::json &node) {
        auto componentsIt = node.find("components");
        if (componentsIt != node.end() && componentsIt->is_array()) {
            for (const auto &componentJson : *componentsIt) {
                if (!componentJson.is_object())
                    continue;
                std::string type = componentJson.value("type_id", componentJson.value("type", std::string()));
                const size_t typeSeparator = type.find_last_of(".:");
                if (typeSeparator != std::string::npos)
                    type = type.substr(typeSeparator + 1);
                if (isUiComponent(type))
                    hasUi = true;
                if (isSceneMeshComponent(type))
                    hasSceneMesh = true;
            }
        }
        auto childrenIt = node.find("children");
        if (childrenIt != node.end() && childrenIt->is_array()) {
            for (const auto &childJson : *childrenIt)
                walk(childJson);
        }
    };

    walk(*rootIt);
    // UI-only prefabs (Canvas / widgets without a mesh renderer) use the static icon.
    const bool isUi = hasUi && !hasSceneMesh;
    m_prefabTypeCache[filePath] = {mtimeNs, isUi};
    return isUi;
}

void ProjectPanel::ProcessPendingThumbnails()
{
    if (!m_engine)
        return;
    m_engine->PumpPreviewTasks();
}

// ════════════════════════════════════════════════════════════════════
// File-type icon system
// ════════════════════════════════════════════════════════════════════

void ProjectPanel::EnsureTypeIconsLoaded()
{
    if (!m_renderer)
        return;
    if (!m_typeIconsLoaded) {
        for (const auto &[_, iconKey] : GetIconMap())
            m_pendingTypeIconIds.insert(iconKey);
        m_pendingTypeIconIds.insert("model_expand_open");
        m_pendingTypeIconIds.insert("model_expand_closed");
        m_pendingTypeIconIds.insert("folder_open");
        m_pendingTypeIconIds.insert("folder_assets");
        m_pendingTypeIconIds.insert("folder_package");
        m_typeIconsLoaded = true;
    }
    for (auto it = m_pendingTypeIconIds.begin(); it != m_pendingTypeIconIds.end();) {
        const uint64_t textureId = m_renderer->GetEditorIconId(*it);
        if (!textureId) {
            ++it;
            continue;
        }
        m_typeIconCache[*it] = textureId;
        it = m_pendingTypeIconIds.erase(it);
    }
}

uint64_t ProjectPanel::GetTypeIconId(const FileItem &item) const
{
    static const std::string kFileIconKey = "file";
    const std::string *key = &kFileIconKey;
    if (!item.importFailed) {
        std::string lookup;
        if (item.type == FileItem::Dir)
            lookup = "__dir__";
        else if (item.type == FileItem::SubMesh)
            lookup = item.ext.empty() ? ".fbx" : item.ext;
        else if (item.type == FileItem::SubTexture)
            lookup = ".png";
        else if (item.type == FileItem::SubMaterial)
            lookup = ".mat";
        else
            lookup = item.ext;

        auto &iconMap = GetIconMap();
        const auto mapIt = iconMap.find(lookup);
        if (mapIt != iconMap.end())
            key = &mapIt->second;
    }

    // Zero only while the icon texture upload is still pending on the GPU.
    const auto it = m_typeIconCache.find(*key);
    return it == m_typeIconCache.end() ? 0 : it->second;
}

// ════════════════════════════════════════════════════════════════════
// Label layout cache
// ════════════════════════════════════════════════════════════════════

float ProjectPanel::GetGridTextLineHeight(InxGUIContext *ctx)
{
    if (m_gridTextLineHeight <= 0.0f)
        m_gridTextLineHeight = std::max(ImGui::GetTextLineHeight(), 14.0f * ctx->GetDpiScale());
    return m_gridTextLineHeight;
}

const ProjectPanel::LabelEntry &ProjectPanel::GetCachedItemLabel(InxGUIContext *ctx, const FileItem &item,
                                                                 float textRegionW)
{
    LabelCacheKey key;
    key.path = item.path;
    key.name = item.name;
    key.type = static_cast<uint8_t>(item.type);
    // Model expand/collapse is shown with a side button, not in the string (avoids missing glyphs).
    key.expanded = false;
    key.widthPx = static_cast<int>(textRegionW);

    auto it = m_labelCache.find(key);
    if (it != m_labelCache.end())
        return it->second;

    // Build display name
    std::string nameDisplay = item.name;
    if (item.type == FileItem::File) {
        auto dot = nameDisplay.rfind('.');
        if (dot != std::string::npos)
            nameDisplay = nameDisplay.substr(0, dot);
    } else if (item.type == FileItem::SubMesh) {
        std::string subLabel = item.name;
        if (item.ext == ".animclip3d" && !subLabel.empty()) {
            auto d = subLabel.rfind('.');
            if (d != std::string::npos) {
                std::string stem = subLabel.substr(0, d);
                std::string ext = subLabel.substr(d);
                stem = StripPipeDisplaySuffix(stem);
                subLabel = std::move(stem) + ext;
            }
        }
        nameDisplay = std::string("  ") + subLabel;
    } else if (item.type == FileItem::SubMaterial || item.type == FileItem::SubTexture) {
        nameDisplay = std::string("  ") + item.name;
    }

    // Wrap on UTF-8 codepoint boundaries; the second line is the only one
    // allowed to elide. Layout is cached, never rebuilt on pointer motion.
    constexpr const char *ellipsis = u8"…";
    const float maxTextW = (std::max)(1.0f, textRegionW - 4.0f * ctx->GetDpiScale());
    LabelEntry entry;
    size_t offset = 0;
    for (int line = 0; line < 2 && offset < nameDisplay.size(); ++line) {
        entry.lineCount = line + 1;
        auto &text = entry.lines[line];
        while (offset < nameDisplay.size()) {
            unsigned int codepoint;
            const int bytes =
                ImTextCharFromUtf8(&codepoint, nameDisplay.data() + offset, nameDisplay.data() + nameDisplay.size());
            const std::string candidate = text + nameDisplay.substr(offset, bytes);
            if (!text.empty() && ctx->CalcTextWidth(candidate) > maxTextW)
                break;
            text = candidate;
            offset += bytes;
        }
        if (line == 1 && offset < nameDisplay.size()) {
            while (!text.empty() && ctx->CalcTextWidth(text + ellipsis) > maxTextW)
                infernux::textlayout::PopBackUtf8Codepoint(text);
            text += ellipsis;
        }
        entry.offsetX[line] = (std::max)(0.0f, (textRegionW - ctx->CalcTextWidth(text)) * 0.5f);
    }
    if (m_labelCache.size() > 4096)
        m_labelCache.clear();
    auto [insertIt, _] = m_labelCache.emplace(std::move(key), std::move(entry));
    return insertIt->second;
}

// ════════════════════════════════════════════════════════════════════
// Grid layout — virtual scrolling
// ════════════════════════════════════════════════════════════════════

ProjectPanel::GridRange ProjectPanel::GetVisibleGridRange(InxGUIContext *ctx, int itemCount, int cols, float rowHeight,
                                                          float startY) const
{
    if (itemCount <= 0 || cols <= 0 || rowHeight <= 0.0f)
        return {0, itemCount, 0.0f, 0.0f};

    float scrollY = std::max(ctx->GetScrollY() - startY, 0.0f);
    float viewportH = std::max(ctx->GetContentRegionAvailHeight(), rowHeight);
    int totalRows = (itemCount + cols - 1) / cols;
    int firstRow = std::max(static_cast<int>(scrollY / rowHeight), 0);
    int visibleRows = std::max(static_cast<int>(viewportH / rowHeight) + 2, 1);
    int lastRow = std::min(totalRows, firstRow + visibleRows);

    GridRange r;
    r.topSpacer = firstRow * rowHeight;
    r.bottomSpacer = std::max(totalRows - lastRow, 0) * rowHeight;
    r.startIndex = firstRow * cols;
    r.endIndex = std::min(itemCount, lastRow * cols);
    return r;
}

// ════════════════════════════════════════════════════════════════════
// Click & keyboard input
// ════════════════════════════════════════════════════════════════════

bool ProjectPanel::IsCtrl(InxGUIContext *ctx) const
{
    return ctx->IsKeyDown(kKeyLeftCtrl) || ctx->IsKeyDown(kKeyRightCtrl);
}

bool ProjectPanel::IsShift(InxGUIContext *ctx) const
{
    return ctx->IsKeyDown(kKeyLeftShift) || ctx->IsKeyDown(kKeyRightShift);
}

void ProjectPanel::HandleItemClick(const FileItem &item, InxGUIContext *ctx)
{
    double now = m_frameTimeNow;
    const bool nativeDoubleClick = ctx->IsMouseDoubleClicked(0);
    const bool repeatedClick =
        AssetSelectionPathKey(m_lastClickedFile) == AssetSelectionPathKey(item.path) && (now - m_lastClickTime) < 0.4;
    const bool doubleClicked = nativeDoubleClick || repeatedClick;
    m_lastClickedFile = item.path;
    m_lastClickTime = now;

    bool ctrl = IsCtrl(ctx);
    bool shift = IsShift(ctx);

    if (ctrl && !doubleClicked) {
        std::vector<std::string> proposed = m_selectedFiles;
        const std::string itemKey = AssetSelectionPathKey(item.path);
        auto it = std::find_if(proposed.begin(), proposed.end(),
                               [&itemKey](const std::string &path) { return AssetSelectionPathKey(path) == itemKey; });
        if (it != proposed.end())
            proposed.erase(it);
        else
            proposed.push_back(item.path);
        PublishSelectionIntent(proposed, proposed.empty() ? "" : proposed.back());
        return;
    }

    if (shift && !doubleClicked && !m_selectedFile.empty() && m_visibleItems) {
        int anchorIdx = -1, targetIdx = -1;
        const std::string anchorKey = AssetSelectionPathKey(m_selectedFile);
        const std::string targetKey = AssetSelectionPathKey(item.path);
        for (int i = 0; i < static_cast<int>(m_visibleItems->size()); ++i) {
            auto &vi = (*m_visibleItems)[i];
            const std::string visibleKey = AssetSelectionPathKey(vi.path);
            if (visibleKey == anchorKey)
                anchorIdx = i;
            if (visibleKey == targetKey)
                targetIdx = i;
        }
        if (anchorIdx >= 0 && targetIdx >= 0) {
            int lo = std::min(anchorIdx, targetIdx);
            int hi = std::max(anchorIdx, targetIdx);
            std::vector<std::string> proposed;
            proposed.reserve(static_cast<size_t>(hi - lo + 1));
            for (int i = lo; i <= hi; ++i)
                proposed.push_back((*m_visibleItems)[i].path);
            PublishSelectionIntent(proposed, item.path);
            return;
        }
    }

    // Normal single select
    PublishSelectionIntent({item.path}, item.path);

    if (item.type == FileItem::Dir) {
        if (doubleClicked) {
            if (RequestDirectoryNavigation(item.path))
                m_lastClickedFile.clear();
        }
    } else if (item.type == FileItem::SubMesh || item.type == FileItem::SubMaterial ||
               item.type == FileItem::SubTexture) {
        // Sub-assets: select only
    } else if (doubleClicked) {
        std::string openKind = "system";
        if (item.ext == ".scene") {
            ExecuteEditorCommand("file.open_scene", item.path, "pointer");
            return;
        } else if (item.ext == ".prefab") {
            openKind = "prefab";
        } else if (item.ext == ".animclip2d") {
            openKind = "animation_clip";
        } else if (item.ext == ".animclip3d") {
            // 3D clips are edited via the Inspector (Python asset_details_renderer).
            return;
        } else if (item.ext == ".animfsm") {
            openKind = "animation_fsm";
        } else if (item.ext == ".particlegraph") {
            openKind = "particle_graph";
        } else if (item.ext == ".animtimeline") {
            openKind = "timeline";
        } else if (item.ext == ".timelinefsm") {
            openKind = "timeline_fsm";
        } else if (item.ext == ".inxpkg") {
            openKind = "inxpackage";
        }
        ExecuteEditorCommand("asset.open", MakeAssetOpenCommandArgument(openKind, item.path), "pointer");
    }
}

bool ProjectPanel::HasSelectedAssets() const
{
    return !GetSelectedPaths().empty();
}

bool ProjectPanel::CanRenameSelectedAsset(const std::string &path) const
{
    const std::string target = path.empty() ? m_selectedFile : path;
    if (target.empty() || IsVirtualSubAssetPath(target))
        return false;
    // An explicit command target is authoritative. Creation commands reach
    // this function before the native grid has necessarily consumed the new
    // global selection, so an older local selection must not reject rename.
    if (!path.empty())
        return true;
    const auto selected = GetSelectedPaths();
    return selected.size() == 1 && FilesystemPathKey(selected.front()) == FilesystemPathKey(target);
}

bool ProjectPanel::BeginRenameSelectedAsset(const std::string &path)
{
    const std::string target = path.empty() ? m_selectedFile : path;
    if (!CanRenameSelectedAsset(path))
        return false;
    if (!path.empty()) {
        PublishSelectionIntent({target}, target);
    }
    BeginRename(target);
    return true;
}

bool ProjectPanel::ExecuteEditorCommand(const std::string &commandId, const std::string &argument,
                                        const std::string &source) const
{
    return executeCommand && executeCommand(commandId, source, argument);
}

bool ProjectPanel::RequestDirectoryNavigation(const std::string &path, const std::string &source) const
{
    return ExecuteEditorCommand("project.navigate_directory", path, source);
}

bool ProjectPanel::RequestAssetLocation(const std::string &path, const std::string &source) const
{
    return ExecuteEditorCommand("project.locate_asset", path, source);
}


} // namespace infernux
