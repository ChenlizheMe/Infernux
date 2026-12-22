#include "ProjectPanelInternal.h"

namespace infernux
{

void ProjectPanel::HandleExternalFileDrops()
{
    // This is handled via callback from Python's InputManager binding
    // since InputManager singleton access is simpler from Python.
    // The Python bootstrap wiring handles this.
}

void ProjectPanel::ReceiveDroppedFiles(const std::vector<std::string> &paths)
{
    ImportExternalAssetBatch(paths, "drag_drop");
}

bool ProjectPanel::ImportExternalAssetBatch(const std::vector<std::string> &paths, const std::string &source)
{
    if (paths.empty() || m_currentPath.empty())
        return false;
    return ExecuteEditorCommand("asset.import_external", MakeAssetImportCommandArgument(paths, m_currentPath), source);
}

// Rename

void ProjectPanel::BeginRename(const std::string &path)
{
    if (path.empty())
        return;
    // Virtual sub-assets are not real files — renaming them would be meaningless.
    if (IsVirtualSubAssetPath(path))
        return;

    m_renamingPath = path;
    auto name = infernux::FromFsPath(fs::u8path(path).filename());
    std::error_code ec;
    if (fs::is_regular_file(fs::u8path(path), ec)) {
        if (const auto *shader = asset_formats::FindShaderSourceKind(name);
            shader && name.size() > shader->suffix.size())
            name.resize(name.size() - shader->suffix.size());
        else if (auto stem = infernux::FromFsPath(fs::u8path(path).stem()); !stem.empty())
            name = std::move(stem);
    }
    m_renameBuf = std::move(name);
    m_renameFocusRequested = true;
    m_renameSkipDeactivateFrames = 2;
    BeginTransientInteraction("rename", "inline_rename", 100, [this]() {
        CancelRename();
        return true;
    });
}

void ProjectPanel::CommitRename()
{
    if (m_renamingPath.empty()) {
        CancelRename();
        return;
    }

    std::string newName(m_renameBuf);
    if (newName.empty()) {
        CancelRename();
        return;
    }

    if (ExecuteEditorCommand("asset.rename", MakeAssetRenameCommandArgument(m_renamingPath, newName), "inline_edit")) {
        // The command publishes one AssetRelocationChange. SelectionService
        // remaps selection and the Project relocation projection remaps the
        // current directory. Do not derive either result a second time here.
        m_pendingCacheInvalidation = true;
    }
    m_renamingPath.clear();
    m_renameSkipDeactivateFrames = 0;
    EndTransientInteraction("rename");
}

void ProjectPanel::CancelRename()
{
    m_renamingPath.clear();
    m_renameSkipDeactivateFrames = 0;
    EndTransientInteraction("rename");
}

// Clipboard

/// Retrieve file paths from the OS clipboard (CF_HDROP on Windows).
std::vector<std::string> ProjectPanel::GetOSClipboardFiles() const
{
    std::vector<std::string> result;
#ifdef INX_PLATFORM_WINDOWS
    if (!OpenClipboard(nullptr))
        return result;

    HANDLE hData = GetClipboardData(CF_HDROP);
    if (hData) {
        HDROP hDrop = static_cast<HDROP>(hData);
        UINT fileCount = DragQueryFileW(hDrop, 0xFFFFFFFF, nullptr, 0);
        for (UINT i = 0; i < fileCount; ++i) {
            UINT len = DragQueryFileW(hDrop, i, nullptr, 0);
            if (len == 0)
                continue;
            std::wstring wpath(len + 1, L'\0');
            DragQueryFileW(hDrop, i, wpath.data(), len + 1);
            wpath.resize(len);
            auto u8str = Utf8FromWidePath(wpath);
            if (!u8str.empty())
                result.push_back(std::move(u8str));
        }
    }
    CloseClipboard();
#endif
    return result;
}

// Move helpers

std::vector<std::string> ProjectPanel::GetDragMoveSources(const std::string &draggedPath) const
{
    auto selected = GetSelectedPaths();
    std::vector<std::string> candidates;
    if (std::find(selected.begin(), selected.end(), draggedPath) != selected.end())
        candidates = selected;
    else
        candidates = {draggedPath};

    // Remove ancestors
    std::sort(candidates.begin(), candidates.end(), [](const std::string &a, const std::string &b) {
        auto sepA = std::count(a.begin(), a.end(), '\\') + std::count(a.begin(), a.end(), '/');
        auto sepB = std::count(b.begin(), b.end(), '\\') + std::count(b.begin(), b.end(), '/');
        if (sepA != sepB)
            return sepA < sepB;
        return a.size() < b.size();
    });

    std::vector<std::string> kept;
    for (auto &p : candidates) {
        bool subsumed = false;
        for (auto &k : kept) {
            if (IsFilesystemPathWithin(p, k)) {
                subsumed = true;
                break;
            }
        }
        if (!subsumed)
            kept.push_back(p);
    }
    return kept;
}

std::string ProjectPanel::ResolveMovePayloadPath(const std::string &payloadType, const std::string &payload) const
{
    if (payload.empty())
        return "";

    // Check if it's a path-based type
    auto &ddMap = GetDragDropMap();
    auto &gdMap = GetGuidDragDropMap();
    bool isPathType = (payloadType == DRAG_TYPE_PROJECT_ITEM);
    if (!isPathType) {
        for (auto &[_, info] : ddMap)
            if (info.payloadType == payloadType) {
                isPathType = true;
                break;
            }
    }
    if (!isPathType) {
        for (auto &[_, info] : gdMap)
            if (info.pathPayloadType == payloadType) {
                isPathType = true;
                break;
            }
    }

    if (isPathType) {
        std::error_code ec;
        return fs::exists(fs::u8path(payload), ec) ? payload : "";
    }

    // GUID-based type
    bool isGuidType = false;
    for (auto &[_, info] : gdMap)
        if (info.guidPayloadType == payloadType) {
            isGuidType = true;
            break;
        }

    if (isGuidType) {
        std::string path;
        if (getPathFromGuid)
            path = getPathFromGuid(payload);
        else if (m_assetDatabase)
            path = m_assetDatabase->GetPathFromGuid(payload);

        std::error_code ec;
        return (!path.empty() && fs::exists(fs::u8path(path), ec)) ? path : "";
    }

    return "";
}

void ProjectPanel::MoveProjectItemsToFolder(const std::string &targetDir, const std::string &payloadType,
                                            const std::string &payload)
{
    std::error_code ec;
    if (targetDir.empty() || !fs::is_directory(fs::u8path(targetDir), ec))
        return;

    auto draggedPath = ResolveMovePayloadPath(payloadType, payload);
    if (draggedPath.empty())
        return;

    auto sources = GetDragMoveSources(draggedPath);
    // Remove items targeting self
    sources.erase(
        std::remove_if(sources.begin(), sources.end(),
                       [&](const std::string &s) { return FilesystemPathKey(s) == FilesystemPathKey(targetDir); }),
        sources.end());

    if (sources.empty())
        return;

    ExecuteEditorCommand("asset.transfer", MakeAssetTransferCommandArgument(sources, targetDir), "drag_drop");
}

// PreRender

void ProjectPanel::PreRender(InxGUIContext *ctx)
{
    (void)ctx;
    m_frameTimeNow = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();

    if (m_currentPath != m_lastNotifiedPath) {
        m_lastNotifiedPath = m_currentPath;
        if (onStateChanged)
            onStateChanged();
    }
}

void ProjectPanel::VisiblePreRender(InxGUIContext *ctx)
{
    const auto preStart = std::chrono::steady_clock::now();
    const auto iconsStart = std::chrono::steady_clock::now();
    EnsureTypeIconsLoaded();
    const auto previewStart = std::chrono::steady_clock::now();
    ProcessPendingThumbnails();
    const auto otherStart = std::chrono::steady_clock::now();
    GetGridTextLineHeight(ctx);

    const auto preEnd = std::chrono::steady_clock::now();
    m_subPreOther += std::chrono::duration<double, std::milli>(preEnd - otherStart).count();
    m_subPrePreview += std::chrono::duration<double, std::milli>(otherStart - previewStart).count();
    m_subPreIcons += std::chrono::duration<double, std::milli>(previewStart - iconsStart).count();
    m_subPreOther += std::chrono::duration<double, std::milli>(iconsStart - preStart).count();
}

// OnRenderContent — main entry

void ProjectPanel::OnRenderContent(InxGUIContext *ctx)
{
    const auto contentStart = std::chrono::steady_clock::now();
    const double sectionsBefore = m_subBreadcrumb + m_subFolderTree + m_subFileGrid;
    const float dpi = ctx->GetDpiScale();
    if (std::abs(dpi - m_lastDpiScale) > 0.001f) {
        m_lastDpiScale = dpi;
        m_gridTextLineHeight = 0.0f;
        m_labelCache.clear();
    }
    // Process any deferred cache invalidation from the previous frame
    // (CommitRename, Delete, Paste, Move / AssetManager invalidate_dir_cache).
    if (m_pendingCacheInvalidation) {
        m_pendingCacheInvalidation = false;
        ClearDirCachesNow();
    }
    if (m_pendingAugmentedCacheInvalidation) {
        m_pendingAugmentedCacheInvalidation = false;
        m_augmentedCache.clear();
        m_projectItemsCacheSource = ProjectItemsCacheSource::None;
        m_projectItemsCachePath.clear();
    }

    const float height = ImGui::GetContentRegionAvail().y;
    const ImVec2 padding = EditorThemeRegistry::Vec2("WORKSPACE_PADDING");
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(0, 0));
    if (ImGui::BeginTable("##project_browser", 2,
                          ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, height))) {
        ImGui::TableSetupColumn("##directories", ImGuiTableColumnFlags_WidthStretch, 0.19f);
        ImGui::TableSetupColumn("##files", ImGuiTableColumnFlags_WidthStretch, 0.81f);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ctx->PushStyleVarVec2(ImGuiStyleVar_WindowPadding, padding.x * dpi, padding.y * dpi);
        const auto folderStart = std::chrono::steady_clock::now();
        if (ctx->BeginChild("FolderTree", 0, height, false, 0, true)) {
            ctx->RecordSemanticWindow("directory_tree", Tr("project.folders"), "project.directory_tree");
            RenderFolderTree(ctx);
        }
        ctx->EndChild();
        m_subFolderTree +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - folderStart).count();
        ImGui::TableSetColumnIndex(1);
        if (ctx->BeginChild("FilePane", 0, height, false,
                            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse, true)) {
            const auto breadcrumbStart = std::chrono::steady_clock::now();
            RenderBreadcrumb(ctx);
            ctx->Separator();
            m_subBreadcrumb +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - breadcrumbStart).count();
            const auto gridStart = std::chrono::steady_clock::now();
            if (ctx->BeginChild("FileGrid", 0, 0, false, 0, true)) {
                ctx->RecordSemanticWindow("file_grid", Tr("project.files"), "project.files");
                if (m_search.IsActive())
                    RenderSearchResults(ctx);
                else
                    RenderFileGrid(ctx);
            }
            ctx->EndChild();
            m_subFileGrid +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gridStart).count();
        }
        ctx->EndChild();
        ctx->PopStyleVar(1);
        ImGui::EndTable();
    }
    ImGui::PopStyleVar();
    m_subTail += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - contentStart).count() -
                 (m_subBreadcrumb + m_subFolderTree + m_subFileGrid - sectionsBefore);
}

// Breadcrumb

void ProjectPanel::RenderBreadcrumb(InxGUIContext *ctx)
{
    if (m_currentPath != m_breadcrumbPath) {
        m_breadcrumbPath = m_currentPath;
        m_breadcrumbSegments.clear();
        const auto root = ToFsPath(GetMinimumBrowsePath());
        auto path = root;
        m_breadcrumbSegments.emplace_back(FromFsPath(root.filename()), FromFsPath(root));
        const auto relative = ToFsPath(m_currentPath).lexically_relative(root);
        for (const auto &part : relative) {
            if (part == ".")
                continue;
            path /= part;
            m_breadcrumbSegments.emplace_back(FromFsPath(part), FromFsPath(path));
        }
    }
    const float dpi = ctx->GetDpiScale();
    const float searchGap = 8.0f * dpi;
    const float avail = ctx->GetContentRegionAvailWidth();
    const float searchW = (std::min)(220.0f * dpi, (std::max)(140.0f * dpi, avail * 0.32f));
    const bool wide = avail >= 600.0f * dpi;
    const float sizeW = (wide ? 112.0f : 24.0f) * dpi;
    const float pathBudget = (std::max)(48.0f * dpi, avail - searchW - sizeW - 2.0f * searchGap);
    const float rowY = ImGui::GetCursorPosY();
    const float rowHeight = 34.0f * dpi;
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(9 * dpi, 5 * dpi));
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, EditorThemeRegistry::Color("ROLE_BG_HOVER"));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, EditorThemeRegistry::Color("ROLE_BG_RAISED"));
    ImGui::BeginChild("##project_breadcrumb", ImVec2(pathBudget, rowHeight), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                          ImGuiWindowFlags_NoBackground);
    ctx->PushUIFont(EditorThemeRegistry::Float("EDITOR_TITLE_FONT_SIZE"));
    ImGui::BeginDisabled(!CanNavigateUpFromCurrent());
    const bool up =
        ctx->IconButton("project_up", "glyphs/folder_up", Tr("project.parent_folder"), 32.0f * dpi, 32.0f * dpi);
    ctx->RecordSemanticItem("button", Tr("project.parent_folder"), CanNavigateUpFromCurrent(), "project.path.up");
    ImGui::EndDisabled();
    if (up)
        RequestDirectoryNavigation(FromFsPath(ToFsPath(m_currentPath).parent_path()));
    for (size_t i = 0; i < m_breadcrumbSegments.size(); ++i) {
        if (m_breadcrumbSegments.size() > 4 && i == 1) {
            ImGui::SameLine(0.0f, 2.0f * dpi);
            if (ctx->IconButton("project_path_more", "glyphs/more", Tr("project.full_path"), 32.0f * dpi, 32.0f * dpi))
                ImGui::OpenPopup("##project_path_segments");
            if (ctx->BeginPopup("##project_path_segments")) {
                for (const auto &[label, path] : m_breadcrumbSegments) {
                    if (ctx->MenuItem(label))
                        RequestDirectoryNavigation(path);
                }
                ctx->EndPopup();
            }
            i = m_breadcrumbSegments.size() - 3;
        }
        const auto &[label, path] = m_breadcrumbSegments[i];
        ImGui::SameLine(0.0f, 3.0f * dpi);
        ImGui::PushID(static_cast<int>(i));
        if (i != 0) {
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::Dummy(ImVec2(12 * dpi, 32 * dpi));
            const auto arrow = ctx->EditorIcon("glyphs/chev_r");
            if (arrow)
                ImGui::GetWindowDrawList()->AddImage(ImTextureRef(static_cast<ImTextureID>(arrow)),
                                                     ImVec2(origin.x, origin.y + 10 * dpi),
                                                     ImVec2(origin.x + 12 * dpi, origin.y + 22 * dpi));
            ImGui::SameLine(0, 3 * dpi);
        }
        if (ImGui::Button(label.c_str(), ImVec2(0, 32 * dpi)))
            RequestDirectoryNavigation(path);
        ctx->RecordSemanticItem("button", label, true, "project.path.segment." + std::to_string(i), std::nullopt,
                                std::nullopt, path);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", path.c_str());
        ImGui::PopID();
    }
    ctx->PopFont();
    ImGui::EndChild();
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(2);
    ctx->SameLine(0.0f, searchGap);
    ImGui::SetCursorPosY(rowY + (rowHeight - ImGui::GetFrameHeight()) * 0.5f);
    ctx->SetNextItemWidth(searchW - 24.0f * dpi);
    if (m_focusSearchNextFrame) {
        ctx->SetKeyboardFocusHere();
        m_focusSearchNextFrame = false;
    }
    ctx->InputTextWithHint("##project_search", Tr("project.search_hint"), m_searchBuf);
    ctx->RecordSemanticItem("text_input", Tr("project.search_hint"), true, "project.search", std::nullopt, std::nullopt,
                            std::string(m_searchBuf));
    (void)m_search.SetQuery(m_searchBuf);
    ImGui::SameLine(0.0f, 3.0f * dpi);
    ImGui::BeginDisabled(!m_search.IsActive());
    if (ctx->IconButton("##clear_project_search", "glyphs/close", Tr("project.clear_search"), 20.0f * dpi,
                        ImGui::GetFrameHeight())) {
        m_searchBuf.clear();
        (void)m_search.SetQuery("");
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, searchGap);
    bool showSize = wide;
    if (!wide) {
        if (ctx->IconButton("project_size", "glyphs/image", Tr("project.icon_size"), sizeW, 22.0f * dpi))
            ImGui::OpenPopup("##project_size");
        showSize = ctx->BeginPopup("##project_size");
    }
    if (showSize) {
        int pixels = static_cast<int>(std::round(ICON_SIZE * m_gridIconScale));
        ImGui::SetNextItemWidth(112.0f * dpi);
        ctx->IntSlider("##project_icon_size", &pixels, 48, 128);
        m_gridIconScale = static_cast<float>(pixels) / ICON_SIZE;
        ctx->RecordSemanticItem("int_slider", Tr("project.icon_size"), true, "project.icon_size", std::nullopt,
                                static_cast<double>(pixels));
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", Tr("project.icon_size").c_str());
        if (!wide)
            ctx->EndPopup();
    }
    UpdateSearchResults();
}

void ProjectPanel::ResetAsyncSearch()
{
    ++m_searchRequestSerial;
    m_searchAsyncState->desiredSerial.store(m_searchRequestSerial, std::memory_order_release);
    m_searchDesiredToken = {};
    m_searchResultToken = {};
    m_searchResults.clear();
    m_searchBusy = false;
}

void ProjectPanel::PollSearchCompletion()
{
    std::unique_ptr<SearchAsyncCompletion> completion;
    {
        std::lock_guard lock(m_searchAsyncState->mutex);
        completion = std::move(m_searchAsyncState->completion);
    }
    if (!completion)
        return;

    m_searchJobInFlight = false;
    if (completion->requestSerial != m_searchRequestSerial)
        return;
    if (completion->cancelled)
        return;
    if (!completion->error.empty()) {
        INXLOG_ERROR("Project search worker failed: ", completion->error);
        if (completion->token == m_searchDesiredToken)
            m_searchResultToken = completion->token;
        m_searchBusy = false;
        return;
    }

    const uint64_t generation = m_assetDatabase ? m_assetDatabase->GetQueryGeneration() : 0;
    const std::string folderRoot = !m_preferredNavPath.empty() ? m_preferredNavPath : m_rootPath;
    if (completion->index && completion->indexGeneration == generation && completion->indexRoot == folderRoot) {
        m_searchIndexGeneration = completion->indexGeneration;
        m_searchIndexRoot = completion->indexRoot;
        m_searchIndex = std::move(completion->index);
    }

    if (completion->token != m_searchDesiredToken)
        return;
    m_searchResults = std::move(completion->results);
    m_searchResultToken = completion->token;
    m_searchBusy = false;
}

void ProjectPanel::ScheduleSearch(const EditorSearchToken &token, uint64_t generation, const std::string &folderRoot)
{
    if (m_searchJobInFlight || !m_assetDatabase)
        return;
    if (!JobSystem::IsAvailable()) {
        m_searchResultToken = token;
        m_searchBusy = false;
        return;
    }

    const uint64_t requestSerial = m_searchRequestSerial;
    const std::string normalizedQuery = m_search.NormalizedQuery();
    const std::string projectRoot = m_rootPath;
    const auto cachedIndex = m_searchIndex && m_searchIndexGeneration == generation && m_searchIndexRoot == folderRoot
                                 ? m_searchIndex
                                 : nullptr;
    const auto catalog =
        cachedIndex ? std::shared_ptr<const AssetCatalogSnapshot>{} : m_assetDatabase->GetCatalogSnapshot();
    const auto asyncState = m_searchAsyncState;

    try {
        JobSystem::Get().Schedule(
            [asyncState, cachedIndex, catalog, token, generation, folderRoot, projectRoot, normalizedQuery,
             requestSerial]() {
                auto completion = std::make_unique<SearchAsyncCompletion>();
                completion->requestSerial = requestSerial;
                completion->token = token;
                completion->indexGeneration = generation;
                completion->indexRoot = folderRoot;
                try {
                    const auto cancelled = [&]() {
                        return asyncState->desiredSerial.load(std::memory_order_acquire) != requestSerial;
                    };
                    completion->cancelled = cancelled();
                    std::shared_ptr<const std::vector<SearchIndexEntry>> index = cachedIndex;
                    if (!completion->cancelled && !index) {
                        auto built = std::make_shared<std::vector<SearchIndexEntry>>();
                        std::unordered_set<std::string> folderPaths;
                        const fs::path rootPath = fs::u8path(folderRoot);
                        if (catalog) {
                            size_t assetCount = 0;
                            for (const auto &[directory, entries] : catalog->GetDirectories()) {
                                if (cancelled()) {
                                    completion->cancelled = true;
                                    break;
                                }
                                (void)directory;
                                assetCount += entries.size();
                            }
                            built->reserve(assetCount);

                            size_t visitedAssets = 0;
                            for (const auto &[directory, entries] : catalog->GetDirectories()) {
                                if (completion->cancelled)
                                    break;
                                (void)directory;
                                for (const AssetCatalogEntry &entry : entries) {
                                    if ((++visitedAssets & 0xffu) == 0u && cancelled()) {
                                        completion->cancelled = true;
                                        break;
                                    }
                                    const std::string &path = entry.path;
                                    if (path.empty() || !ProjectPanel::ShouldShow(entry.name))
                                        continue;

                                    std::string rel = path;
                                    std::string relativePath;
                                    if (!projectRoot.empty() &&
                                        infernux::TryMakeRelativeFilesystemPath(path, projectRoot, relativePath, true))
                                        rel = std::move(relativePath);

                                    FileItem item;
                                    item.type = FileItem::File;
                                    item.name = entry.name;
                                    item.path = path;
                                    item.ext = asset_formats::SourceExtension(path);
                                    item.resourceType = entry.resourceType;
                                    item.importFailed = !entry.importError.empty();

                                    SearchIndexEntry indexed;
                                    indexed.item = std::move(item);
                                    indexed.sortKey = EditorSearchModel::Normalize(entry.name);
                                    indexed.searchKey = indexed.sortKey + "\n" + EditorSearchModel::Normalize(rel);
                                    built->push_back(std::move(indexed));

                                    fs::path parent = fs::u8path(path).parent_path();
                                    while (!folderRoot.empty() && !parent.empty()) {
                                        const std::string parentString = infernux::FromFsPath(parent);
                                        std::string ignored;
                                        if (!infernux::TryMakeRelativeFilesystemPath(parentString, folderRoot, ignored,
                                                                                     true))
                                            break;
                                        if (parent == rootPath)
                                            break;
                                        folderPaths.insert(parentString);
                                        const fs::path next = parent.parent_path();
                                        if (next == parent)
                                            break;
                                        parent = next;
                                    }
                                }
                            }
                        }

                        size_t visitedFolders = 0;
                        for (const std::string &path : folderPaths) {
                            if ((++visitedFolders & 0xffu) == 0u && cancelled()) {
                                completion->cancelled = true;
                                break;
                            }
                            FileItem item;
                            item.type = FileItem::Dir;
                            item.path = path;
                            item.name = infernux::FromFsPath(fs::u8path(path).filename());
                            if (!ProjectPanel::ShouldShow(item.name))
                                continue;

                            std::string rel = path;
                            std::string relativePath;
                            if (!projectRoot.empty() &&
                                infernux::TryMakeRelativeFilesystemPath(path, projectRoot, relativePath, true))
                                rel = std::move(relativePath);

                            SearchIndexEntry indexed;
                            indexed.item = std::move(item);
                            indexed.sortKey = EditorSearchModel::Normalize(indexed.item.name);
                            indexed.searchKey = indexed.sortKey + "\n" + EditorSearchModel::Normalize(rel);
                            built->push_back(std::move(indexed));
                        }

                        if (!completion->cancelled) {
                            std::sort(built->begin(), built->end(),
                                      [](const SearchIndexEntry &left, const SearchIndexEntry &right) {
                                          if (left.item.type != right.item.type)
                                              return left.item.type < right.item.type;
                                          if (left.sortKey != right.sortKey)
                                              return left.sortKey < right.sortKey;
                                          return left.item.path < right.item.path;
                                      });
                            completion->cancelled = cancelled();
                        }
                        if (!completion->cancelled)
                            index = std::move(built);
                    }

                    if (!completion->cancelled)
                        completion->index = index;
                    completion->results.reserve((std::min)(kMaxSearchResults, index ? index->size() : size_t{0}));
                    size_t visitedMatches = 0;
                    if (!completion->cancelled && index) {
                        for (const SearchIndexEntry &indexed : *index) {
                            if ((++visitedMatches & 0xffu) == 0u && cancelled()) {
                                completion->cancelled = true;
                                completion->results.clear();
                                break;
                            }
                            if (indexed.searchKey.find(normalizedQuery) == std::string::npos)
                                continue;
                            completion->results.push_back(indexed.item);
                            if (completion->results.size() == kMaxSearchResults)
                                break;
                        }
                        if (cancelled()) {
                            completion->cancelled = true;
                            completion->results.clear();
                        }
                    }
                } catch (const std::exception &exception) {
                    completion->error = exception.what();
                } catch (...) {
                    completion->error = "unknown exception";
                }

                std::lock_guard lock(asyncState->mutex);
                if (!asyncState->completion || asyncState->completion->requestSerial <= completion->requestSerial)
                    asyncState->completion = std::move(completion);
            },
            JobDomain::Asset, JobPriority::Low);
        m_searchJobInFlight = true;
        m_searchBusy = true;
    } catch (const std::exception &exception) {
        INXLOG_ERROR("Could not schedule Project search: ", exception.what());
        m_searchBusy = false;
    }
}

void ProjectPanel::UpdateSearchResults()
{
    const uint64_t generation = m_assetDatabase ? m_assetDatabase->GetQueryGeneration() : 0;
    const std::string folderRoot = !m_preferredNavPath.empty() ? m_preferredNavPath : m_rootPath;
    const EditorSearchToken token = m_search.MakeToken(generation, folderRoot);
    if (token != m_searchDesiredToken) {
        ++m_searchRequestSerial;
        m_searchAsyncState->desiredSerial.store(m_searchRequestSerial, std::memory_order_release);
        m_searchDesiredToken = token;
        m_searchResults.clear();
        m_searchBusy = m_search.IsActive();
    }
    PollSearchCompletion();
    if (!m_search.IsActive()) {
        m_searchResultToken = token;
        m_searchIndexRoot = folderRoot;
        m_searchBusy = false;
        return;
    }
    if (token == m_searchResultToken)
        return;
    ScheduleSearch(token, generation, folderRoot);
}

void ProjectPanel::RenderSearchResults(InxGUIContext *ctx)
{
    if (m_searchResults.empty()) {
        ctx->EmptyState("##project_search_empty", "glyphs/search",
                        Tr(m_searchBusy ? "project.searching" : "project.search_no_results"), Tr("project.search_hint"),
                        0.0f, false);
        return;
    }

    FileItem activatedItem;
    bool hasActivatedItem = false;
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(m_searchResults.size()));
    while (!hasActivatedItem && clipper.Step()) {
        for (int itemIndex = clipper.DisplayStart; itemIndex < clipper.DisplayEnd; ++itemIndex) {
            const FileItem &item = m_searchResults[static_cast<size_t>(itemIndex)];
            std::string rel = item.path;
            if (!m_rootPath.empty()) {
                std::string tmp;
                if (infernux::TryMakeRelativeFilesystemPath(item.path, m_rootPath, tmp, true))
                    rel = std::move(tmp);
            }

            const std::string kind =
                (item.type == FileItem::Dir) ? Tr("project.search_folder") : Tr("project.search_asset");
            // Show "Name — relative/path" so users can tell duplicates apart.
            const std::string label = item.name + "  —  " + rel + "  (" + kind + ")##search_" + item.path;
            if (!ctx->Selectable(label, false))
                continue;

            // Keep a stable copy. Clearing m_searchResults while item still refers to
            // one of its elements leaves a dangling reference and made activation
            // intermittently navigate to an invalid path.
            activatedItem = item;
            hasActivatedItem = true;
            break;
        }
    }

    if (!hasActivatedItem)
        return;

    // Search activation is an explicit navigation intent. Only leave search
    // mode after the global interaction core accepts the target.
    const bool accepted = activatedItem.type == FileItem::Dir ? RequestDirectoryNavigation(activatedItem.path)
                                                              : RequestAssetLocation(activatedItem.path);
    if (!accepted)
        return;
    m_searchBuf.clear();
    (void)m_search.Clear();
    ResetAsyncSearch();
}

// Folder tree

void ProjectPanel::RebuildFolderTreeRows()
{
    ++m_folderTreeRebuilds;
    m_folderTreeRows.clear();
    m_folderTreeRowsDirectoryRevision = m_directoryRevision;
    m_folderTreeRowsProjectionRevision = m_folderTreeProjection.Revision();
    m_folderTreeAppliedProjectionRevision = UINT64_MAX;

    if (m_rootPath.empty())
        return;

    auto *rootSnapshot = GetDirSnapshot(m_rootPath);
    if (!rootSnapshot)
        return;

    const auto rootName = infernux::FromFsPath(fs::u8path(m_rootPath).filename());
    m_folderTreeRows.push_back({m_rootPath, rootName, rootName + "###" + m_rootPath, FilesystemPathKey(m_rootPath),
                                "project.folder.root", 0, !rootSnapshot->dirs.empty(), true,
                                m_folderTreeProjection.IsExpanded(m_rootPath)});

    std::function<void(const std::string &, DirSnapshot *, int)> appendChildren;
    appendChildren = [&](const std::string &parentPath, DirSnapshot *parentSnapshot, int depth) {
        if (!parentSnapshot || !m_folderTreeProjection.IsExpanded(parentPath))
            return;

        for (const auto &directory : parentSnapshot->dirs) {
            auto *meta = GetDirTreeMeta(directory.path);
            const bool hasSubdirs = meta != nullptr && meta->hasSubdirs;
            m_folderTreeRows.push_back({directory.path, directory.name, directory.name + "###" + directory.path,
                                        FilesystemPathKey(directory.path), MakeProjectFolderSemanticId(directory.path),
                                        depth, hasSubdirs, false, m_folderTreeProjection.IsExpanded(directory.path)});
            if (hasSubdirs && m_folderTreeProjection.IsExpanded(directory.path))
                appendChildren(directory.path, GetDirSnapshot(directory.path), depth + 1);
        }
    };
    appendChildren(m_rootPath, rootSnapshot, 1);
}

void ProjectPanel::RenderFolderTree(InxGUIContext *ctx)
{
    if (m_folderTreeRowsDirectoryRevision != m_directoryRevision ||
        m_folderTreeRowsProjectionRevision != m_folderTreeProjection.Revision())
        RebuildFolderTreeRows();

    if (m_folderTreeRows.empty()) {
        ctx->Label(Tr("project.no_project_path"));
    } else {
        const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
        const float baseX = ctx->GetCursorPosX();
        const float indent = ImGui::GetStyle().IndentSpacing;
        const std::string &currentPathKey = m_currentPathKey;
        const uint64_t projectionRevision = m_folderTreeRowsProjectionRevision;
        const bool syncExpandedState = m_folderTreeAppliedProjectionRevision != projectionRevision;
        auto renderRow = [&](int index) {
            const auto &row = m_folderTreeRows[static_cast<size_t>(index)];
            ++m_folderRowsSubmitted;
            int flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                        ImGuiTreeNodeFlags_FramePadding | ImGuiTreeNodeFlags_NoTreePushOnOpen;
            const bool selected = currentPathKey == row.pathKey;
            if (selected)
                flags |= ImGuiTreeNodeFlags_Selected;
            if (!row.hasSubdirs)
                flags |= ImGuiTreeNodeFlags_Leaf;

            if (row.hasSubdirs && syncExpandedState)
                ctx->SetNextItemOpen(row.expanded, ImGuiCond_Always);
            ctx->SetCursorPosX(baseX + static_cast<float>(row.depth) * indent);

            // TreeNodeEx on the context wrapper performs a second semantic
            // capture check for every row. The Project panel already knows
            // whether capture is active, so use the native call on the hot
            // path and explicitly preserve the wrapper's generic semantic
            // record when capture is requested.
            const bool open = ImGui::TreeNodeEx(row.imguiId.c_str(), static_cast<ImGuiTreeNodeFlags>(flags), "");
            const bool toggledOpen = row.hasSubdirs && ImGui::IsItemToggledOpen();
            const ImVec2 rowMin = ImGui::GetItemRectMin();
            const ImVec2 rowMax = ImGui::GetItemRectMax();
            const float iconSize = 16.0f * ctx->GetDpiScale();
            const float iconX = rowMin.x + ImGui::GetTreeNodeToLabelSpacing();
            const float iconY = rowMin.y + (rowMax.y - rowMin.y - iconSize) * 0.5f;
            const char *iconKey = row.name == "Assets"                              ? "folder_assets"
                                  : row.name == "Packages" || row.name == "plugins" ? "folder_package"
                                  : open                                            ? "folder_open"
                                                                                    : "folder";
            const auto icon = m_typeIconCache.find(iconKey);
            if (icon != m_typeIconCache.end())
                ImGui::GetWindowDrawList()->AddImage(ImTextureRef(static_cast<ImTextureID>(icon->second)),
                                                     ImVec2(iconX, iconY), ImVec2(iconX + iconSize, iconY + iconSize));
            ImGui::RenderTextClipped(ImVec2(iconX + iconSize + 6.0f * ctx->GetDpiScale(), rowMin.y), rowMax,
                                     row.name.c_str(), nullptr, nullptr, ImVec2(0.0f, 0.5f));
            if (captureSemantics) {
                ctx->RecordSemanticItem("tree_node", row.imguiId);
                ctx->RecordSemanticItem("project_folder", row.name, true, row.semanticId, selected);
            }
            if (toggledOpen) {
                ExecuteEditorCommand("project.set_folder_expanded", MakeTreeExpandedCommandArgument(row.path, open),
                                     "pointer");
            } else if (ctx->IsItemClicked()) {
                RequestDirectoryNavigation(row.path);
            }
        };

        // ImGuiListClipper has a fixed setup cost. A small tree is already
        // fully visible in normal panel sizes, so submit it directly; larger
        // projects retain the clipped path and its scrolling behavior.
        constexpr size_t kFolderTreeClipperThreshold = 32;
        if (m_folderTreeRows.size() <= kFolderTreeClipperThreshold) {
            m_folderRowsVisible += static_cast<uint64_t>(m_folderTreeRows.size());
            for (int index = 0; index < static_cast<int>(m_folderTreeRows.size()); ++index)
                renderRow(index);
        } else {
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<int>(m_folderTreeRows.size()));
            while (clipper.Step()) {
                m_folderRowsVisible += static_cast<uint64_t>(std::max(clipper.DisplayEnd - clipper.DisplayStart, 0));
                for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index)
                    renderRow(index);
            }
            clipper.End();
        }
        m_folderTreeAppliedProjectionRevision = projectionRevision;
    }

    float remainH = ctx->GetContentRegionAvailHeight();
    if (remainH > 4.0f * ctx->GetDpiScale()) {
        ctx->InvisibleButton("##folder_tree_empty_area", ctx->GetContentRegionAvailWidth(), remainH);
        if (ctx->IsItemClicked(0))
            PublishSelectionIntent({}, "");
    }
}

// File grid

void ProjectPanel::RenderFileGrid(InxGUIContext *ctx)
{
    const auto dataStart = std::chrono::steady_clock::now();
    std::string requestedContextTarget;
    bool requestedBackgroundContext = false;
    bool contextMenuRendered = false;

    // A popup owns an independent ImGui lifecycle once it has opened.  Asset
    // snapshots may legitimately be unavailable for a frame while the
    // asynchronous directory model changes, and navigation deliberately
    // returns early after replacing that model.  Neither event may skip an
    // already-open context menu or make its command payload/focus flicker.
    if (ImGui::IsPopupOpen("ProjectContextMenu")) {
        const auto contextStart = std::chrono::steady_clock::now();
        RenderContextMenu(ctx);
        m_subGridContext +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - contextStart).count();
        contextMenuRendered = true;
    }

    auto *snapshot = m_currentPath.empty() ? nullptr : GetDirSnapshot(m_currentPath);
    if (!snapshot) {
        ctx->Label(Tr("project.invalid_path"));
        m_subGridData +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dataStart).count();
        return;
    }

    auto *items = GetProjectItems(m_currentPath, snapshot);
    if (!items) {
        m_subGridData +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dataStart).count();
        return;
    }

    // Grid config
    const float dpi = ctx->GetDpiScale();
    const ImGuiIO &io = ImGui::GetIO();
    if (ImGui::IsWindowHovered() && io.KeyCtrl && io.MouseWheel != 0.0f) {
        m_gridIconScale = std::clamp(m_gridIconScale + io.MouseWheel * 0.125f, 0.75f, 2.0f);
        ImGui::SetKeyOwner(ImGuiKey_MouseWheelY, ImGui::GetID("##project_grid_zoom"));
    }
    const float iconSize = static_cast<float>(ICON_SIZE) * dpi * m_gridIconScale;
    const float cellWidth = iconSize + static_cast<float>(GRID_PADDING) * dpi;
    float avail_w = ctx->GetContentRegionAvailWidth();
    int cols = std::max(static_cast<int>(avail_w / cellWidth), 1);
    float rowHeight = iconSize + 2.0f * GetGridTextLineHeight(ctx) + (GRID_PADDING + 8.0f) * dpi;

    if (items->empty()) {
        ctx->EmptyState("##project_empty", "folder", Tr("project.empty_folder"), Tr("project.right_click_hint"));
        if (ctx->IsItemClicked(1))
            requestedBackgroundContext = true;
        if (ctx->IsItemClicked(0))
            PublishSelectionIntent({}, "");
        RenderFolderDropTarget(ctx, m_currentPath);
    }

    // Virtual scrolling
    float gridStartY = ctx->GetCursorPosY();
    int itemCount = static_cast<int>(items->size());
    auto range = GetVisibleGridRange(ctx, itemCount, cols, rowHeight, gridStartY);
    m_gridItemsVisible += static_cast<uint64_t>(std::max(range.endIndex - range.startIndex, 0));
    const ImGuiPayload *dragPayload = ImGui::GetDragDropPayload();
    bool hasDragPayload = (dragPayload != nullptr);
    bool hasHierarchyDragPayload = hasDragPayload && dragPayload->IsDataType(DRAG_TYPE_HIERARCHY_GO);
    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    ImVec2 semanticBackgroundMin(0.0f, 0.0f);
    ImVec2 semanticBackgroundMax(0.0f, 0.0f);
    const auto itemsStart = std::chrono::steady_clock::now();
    m_subGridData += std::chrono::duration<double, std::milli>(itemsStart - dataStart).count();

    if (ctx->BeginTable("FileGrid", cols, 0, 0.0f)) {
        m_visibleItems = items;

        if (range.topSpacer > 0.0f) {
            ctx->TableNextRow();
            ctx->TableSetColumnIndex(0);
            ctx->Dummy(1.0f, range.topSpacer);
            ctx->TableNextRow();
        }

        ImDrawList *drawList = ImGui::GetWindowDrawList();

        // Resolve theme colors ONCE per frame (the registry lookups allocate a
        // temp std::string per call; doing it per-item was a measurable hit).
        const ImVec4 cAccent = ProjectAccentColor();
        const ImVec4 cHover = ProjectHoverColor();
        const ImU32 cHoverFill = ImGui::ColorConvertFloat4ToU32(ImVec4(cHover.x, cHover.y, cHover.z, 0.90f));
        // Uniform neutral tint drawn ON TOP of the whole cell on hover (covers
        // full-bleed thumbnails AND the model expand strip with ONE colour).
        const ImU32 cHoverTopTint = ImGui::ColorConvertFloat4ToU32(ImVec4(cHover.x, cHover.y, cHover.z, 0.22f));
        const ImU32 cSelFill = ImGui::ColorConvertFloat4ToU32(ImVec4(cAccent.x, cAccent.y, cAccent.z, 0.16f));
        const ImU32 cSelOutline = ProjectSelectionOutlineColor();
        const ImU32 cSubAssetBg = ProjectSubAssetCellBg();
        const ImU32 cExpandBg = ProjectExpandStripBg(false);
        const ImU32 cExpandBgHover = ProjectExpandStripBg(true);
        const ImU32 cTexture = ImGui::GetColorU32(EditorThemeRegistry::Color("DOMAIN_TEXTURE"));
        const ImU32 cMaterial = ImGui::GetColorU32(EditorThemeRegistry::Color("DOMAIN_MATERIAL"));
        const ImU32 cGeometry = ImGui::GetColorU32(EditorThemeRegistry::Color("DOMAIN_GEOMETRY"));
        const ImU32 cWorld = ImGui::GetColorU32(EditorThemeRegistry::Color("DOMAIN_WORLD"));
        const float cellW = avail_w / static_cast<float>(cols);

        // Use the same hover and selection feedback for every cell type.
        // Draw the fill behind the icon in the table background channel and
        // place the selection outline outside the icon.
        auto drawCellFeedback = [&](const ImVec2 &g0, const ImVec2 &g1, bool hovered, bool selected) {
            if (hovered || selected) {
                ImGui::TablePushBackgroundChannel();
                if (hovered)
                    drawList->AddRectFilled(g0, g1, cHoverFill, 0.0f);
                if (selected)
                    drawList->AddRectFilled(g0, g1, cSelFill, 0.0f);
                ImGui::TablePopBackgroundChannel();
            }
            // Single uniform tint on top → consistent hover for thumbnails, full-bleed
            // images and model expand-strips alike (no second accent-coloured patch).
            if (hovered)
                drawList->AddRectFilled(g0, g1, cHoverTopTint, 0.0f);
            if (selected) {
                // The outline sits 2px OUTSIDE the icon box. For the leftmost/topmost
                // column that 2px falls into the window-padding band, outside the
                // cell clip rect, so it would be cropped. Briefly widen the clip rect
                // (still well within the panel's padding) so the full outline shows.
                const ImVec2 cMin = drawList->GetClipRectMin();
                const ImVec2 cMax = drawList->GetClipRectMax();
                drawList->PushClipRect(ImVec2(cMin.x - 4.0f * dpi, cMin.y - 4.0f * dpi),
                                       ImVec2(cMax.x + 4.0f * dpi, cMax.y + 4.0f * dpi), false);
                drawList->AddRect(ImVec2(g0.x + dpi, g0.y + dpi), ImVec2(g1.x - dpi, g1.y - dpi), cSelOutline, 0.0f, 0,
                                  kProjectSelectionOutlineThickness * dpi);
                drawList->PopClipRect();
            }
        };

        for (int i = range.startIndex; i < range.endIndex; ++i) {
            auto &item = (*items)[i];
            ++m_gridItemsSubmitted;
            ctx->TableNextColumn();
            ImGui::PushID(i);

            std::string fallbackSelectionKey;
            const std::string *selectionKey = &item.selectionKey;
            if (selectionKey->empty()) {
                fallbackSelectionKey = AssetSelectionPathKey(item.path);
                selectionKey = &fallbackSelectionKey;
            }

            const bool isSubAsset = (item.type == FileItem::SubMaterial || item.type == FileItem::SubMesh ||
                                     item.type == FileItem::SubTexture);
            const std::string itemSemanticId = captureSemantics ? MakeProjectItemSemanticId(item) : std::string{};
            const ImVec2 cellTopLeft = ImGui::GetCursorScreenPos();

            // A filled vertical grid still has real, pointer-receiving space to the
            // right of each fixed-width icon. Retain one such gutter as the
            // request-only semantic fallback for background context actions.
            if (captureSemantics && semanticBackgroundMax.x <= semanticBackgroundMin.x) {
                const float semanticGutterInset = 3.0f * dpi;
                const float gutterWidth = cellW - iconSize;
                if (gutterWidth > semanticGutterInset * 2.0f) {
                    semanticBackgroundMin =
                        ImVec2(cellTopLeft.x + iconSize + semanticGutterInset, cellTopLeft.y + semanticGutterInset);
                    semanticBackgroundMax = ImVec2(cellTopLeft.x + cellW - semanticGutterInset,
                                                   cellTopLeft.y + iconSize - semanticGutterInset);
                }
            }

            const auto isSubAssetItem = [](const FileItem &it) {
                return it.type == FileItem::SubMaterial || it.type == FileItem::SubMesh ||
                       it.type == FileItem::SubTexture;
            };

            // Expanded model on this row: draw the left portion of the inline strip so it
            // bridges into the first sub-asset cell on the same row.
            const bool isModelFile = (item.type == FileItem::File && !item.importFailed && IsModelExt(item.ext));
            if (isModelFile && m_modelTreeProjection.IsExpanded(item.path)) {
                const bool nextIsSubSameRow = (i + 1 < itemCount) && isSubAssetItem((*items)[i + 1]) &&
                                              (*items)[i + 1].parentPath == item.path && ((i + 1) % cols) != 0;
                if (nextIsSubSameRow) {
                    const ImVec2 bgMin(cellTopLeft.x, cellTopLeft.y);
                    const ImVec2 bgMax(cellTopLeft.x + cellW, cellTopLeft.y + iconSize);
                    ImGui::TablePushBackgroundChannel();
                    drawList->AddRectFilled(bgMin, bgMax, cSubAssetBg, 0.0f);
                    ImGui::TablePopBackgroundChannel();
                }
            }

            if (isSubAsset) {
                // Icon-row band only (labels stay transparent). Width is limited to
                // icon columns — extend left to the parent model, right only into the
                // next sibling on the same row (never bleed into unrelated columns).
                const bool prevIsParent =
                    (i > 0) && (*items)[i - 1].type == FileItem::File && (*items)[i - 1].path == item.parentPath;
                const bool prevIsSibling =
                    (i > 0) && isSubAssetItem((*items)[i - 1]) && (*items)[i - 1].parentPath == item.parentPath;
                const bool nextIsSibling = (i + 1 < itemCount) && isSubAssetItem((*items)[i + 1]) &&
                                           (*items)[i + 1].parentPath == item.parentPath && ((i + 1) % cols) != 0;

                float stripLeft = cellTopLeft.x;
                if (prevIsParent)
                    stripLeft = cellTopLeft.x - cellW; // connect back into the parent model cell
                else if (!prevIsSibling)
                    stripLeft = cellTopLeft.x; // first on a wrapped row — icon column only

                float stripRight = cellTopLeft.x + iconSize;
                if (nextIsSibling)
                    stripRight = cellTopLeft.x + cellW; // bridge to the next sibling cell

                const ImVec2 cellBgMin(stripLeft, cellTopLeft.y);
                const ImVec2 cellBgMax(stripRight, cellTopLeft.y + iconSize);
                ImGui::TablePushBackgroundChannel();
                drawList->AddRectFilled(cellBgMin, cellBgMax, cSubAssetBg, 0.0f);
                ImGui::TablePopBackgroundChannel();
            }

            const bool isSelected = m_selectedSet.find(*selectionKey) != m_selectedSet.end();
            // Record cell start position for full-cell drop overlay later
            // Resolve display texture (inline for speed)
            uint64_t displayTexId = 0;
            bool isUiPrefab = false;
            const ImU32 previewDomain = item.type == FileItem::Dir                                      ? 0
                                        : item.type == FileItem::SubTexture || IsImageExt(item.ext)     ? cTexture
                                        : item.type == FileItem::SubMaterial || IsMaterialExt(item.ext) ? cMaterial
                                        : item.type == FileItem::SubMesh || IsModelExt(item.ext)        ? cGeometry
                                        : item.ext == ".prefab"                                         ? cWorld
                                                                                                        : 0;
            if (item.importFailed) {
                // The type placeholder remains visible with a warning below.
            } else if (item.type == FileItem::SubMesh) {
                if (item.path.find(infernux::ModelMeshToken) != std::string::npos)
                    displayTexId = GetModelThumbnail(item.path);
            } else if (item.type == FileItem::SubTexture) {
                displayTexId = GetThumbnail(item.path, item.mtimeNs);
            } else if (item.type == FileItem::SubMaterial) {
                displayTexId = GetEmbeddedMaterialThumbnail(item);
            } else if (item.type == FileItem::File) {
                if (IsImageExt(item.ext))
                    displayTexId = GetThumbnail(item.path, item.mtimeNs);
                else if (IsMaterialExt(item.ext))
                    displayTexId = GetMaterialThumbnail(item.path, item.mtimeNs);
                else if (IsModelExt(item.ext))
                    displayTexId = GetModelThumbnail(item.path);
                else if (item.ext == ".prefab") {
                    isUiPrefab = IsUiPrefabFile(item.path, item.mtimeNs);
                    if (!isUiPrefab)
                        displayTexId = GetModelThumbnail(item.path);
                }
            }
            const bool previewReady = displayTexId != 0 && previewDomain != 0;
            if (displayTexId == 0)
                displayTexId = GetTypeIconId(item);

            // Render icon (model: thumbnail on the left + narrow expand strip, same height)
            const float stripW = isModelFile ? kModelExpandStripW * dpi : 0.0f;
            const float thumbW = (stripW > 0.0f) ? (iconSize - stripW) : iconSize;

            if (displayTexId != 0) {
                int srcW = 0;
                int srcH = 0;
                if (item.type == FileItem::SubMaterial) {
                    srcW = 200;
                    srcH = 200;
                } else if (item.type == FileItem::File) {
                    if (IsImageExt(item.ext) && m_engine) {
                        const std::string resourceKey = std::string("tex|") + item.path;
                        int readyW = 0;
                        int readyH = 0;
                        const auto sizeIt = m_texturePreviewSizes.find(resourceKey);
                        if (sizeIt != m_texturePreviewSizes.end() && sizeIt->second.textureId == displayTexId) {
                            readyW = sizeIt->second.width;
                            readyH = sizeIt->second.height;
                        } else {
                            const auto readySize = m_engine->GetTexturePreviewSize(resourceKey);
                            readyW = readySize.first;
                            readyH = readySize.second;
                            m_texturePreviewSizes.insert_or_assign(
                                resourceKey, TexturePreviewSizeCacheEntry{displayTexId, readyW, readyH});
                        }
                        srcW = readyW;
                        srcH = readyH;
                    } else if (IsMaterialExt(item.ext)) {
                        srcW = 200;
                        srcH = 200;
                    } else if (IsModelExt(item.ext) || item.ext == ".prefab") {
                        srcW = 256;
                        srcH = 256;
                    }
                }

                ImGui::BeginGroup();
                // InvisibleButton for hit-testing; AddImage for drawing
                ImGui::InvisibleButton("##ic", ImVec2(thumbW, iconSize));
                if (captureSemantics)
                    ctx->RecordSemanticItem("project_item", item.name, true, itemSemanticId, isSelected);
                const bool thumbHovered = ImGui::IsItemHovered();
                const bool thumbClicked =
                    thumbHovered && ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !hasDragPayload;
                const bool thumbRmb = ImGui::IsItemClicked(1);
                ImVec2 rMin = ImGui::GetItemRectMin();
                ImVec2 rMax = ImGui::GetItemRectMax();
                ImVec2 drawMin = rMin;
                ImVec2 drawMax = rMax;
                if (srcW > 0 && srcH > 0) {
                    const float scale =
                        std::min(thumbW / static_cast<float>(srcW), iconSize / static_cast<float>(srcH));
                    const float drawW = std::max(1.0f, static_cast<float>(srcW) * scale);
                    const float drawH = std::max(1.0f, static_cast<float>(srcH) * scale);
                    drawMin.x += (thumbW - drawW) * 0.5f;
                    drawMin.y += (iconSize - drawH) * 0.5f;
                    drawMax = ImVec2(drawMin.x + drawW, drawMin.y + drawH);
                }
                if (previewDomain && !previewReady) {
                    const ImVec2 center((drawMin.x + drawMax.x) * 0.5f, (drawMin.y + drawMax.y) * 0.5f);
                    const ImVec2 half((drawMax.x - drawMin.x) * 0.33f, (drawMax.y - drawMin.y) * 0.33f);
                    drawMin = ImVec2(center.x - half.x, center.y - half.y);
                    drawMax = ImVec2(center.x + half.x, center.y + half.y);
                }
                drawList->AddImage(ImTextureRef(static_cast<ImTextureID>(displayTexId)), drawMin, drawMax);
                if (previewDomain) {
                    const float corner = iconSize * 0.16f;
                    const float stripe = std::max(3.0f * dpi, iconSize * 0.05f);
                    drawList->AddTriangleFilled(ImVec2(rMax.x - corner, rMin.y), ImVec2(rMax.x, rMin.y),
                                                ImVec2(rMax.x, rMin.y + corner), previewDomain);
                    drawList->AddRectFilled(ImVec2(rMin.x, rMax.y - stripe), rMax, previewDomain);
                    if (item.importFailed) {
                        const auto warning = ctx->EditorIcon("glyphs/warn");
                        if (warning)
                            drawList->AddImage(
                                (ImTextureID)(intptr_t)warning, ImVec2(rMin.x + 3 * dpi, rMax.y - stripe - 15 * dpi),
                                ImVec2(rMin.x + 15 * dpi, rMax.y - stripe - 3 * dpi), ImVec2(0, 0), ImVec2(1, 1),
                                ImGui::GetColorU32(EditorThemeRegistry::Color("LOG_WARNING")));
                    }
                }
                if (isModelFile) {
                    ImGui::SameLine(0.0f, 0.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0.0f, 0.0f));
                    const bool ex = m_modelTreeProjection.IsExpanded(item.path);
                    uint64_t expandTex = 0;
                    if (ex) {
                        auto eit = m_typeIconCache.find("model_expand_open");
                        expandTex = eit != m_typeIconCache.end() ? eit->second : 0;
                    } else {
                        auto eit = m_typeIconCache.find("model_expand_closed");
                        expandTex = eit != m_typeIconCache.end() ? eit->second : 0;
                    }
                    // Hit target always; glyph draws when the expand texture is live (no text fallback).
                    ImGui::InvisibleButton("##mdlexpand", ImVec2(stripW, iconSize));
                    const bool expandHovered = ImGui::IsItemHovered();
                    const bool expandClicked = ImGui::IsItemClicked(0) && !hasDragPayload;
                    const ImVec2 ex0 = ImGui::GetItemRectMin();
                    const ImVec2 ex1 = ImGui::GetItemRectMax();
                    drawList->AddRectFilled(ex0, ex1, expandHovered ? cExpandBgHover : cExpandBg, 0.0f);
                    if (expandTex != 0) {
                        const float exW = ex1.x - ex0.x;
                        const float exH = ex1.y - ex0.y;
                        const float srcW = kModelExpandIconSrcPx;
                        const float srcH = kModelExpandIconSrcPx;
                        const float gScale = std::min(exW / srcW, exH / srcH);
                        const float dW = std::max(1.0f, srcW * gScale);
                        const float dH = std::max(1.0f, srcH * gScale);
                        const float cx = (ex0.x + ex1.x) * 0.5f;
                        const float cy = (ex0.y + ex1.y) * 0.5f;
                        const ImVec2 dmin(cx - dW * 0.5f, cy - dH * 0.5f);
                        const ImVec2 dmax(cx + dW * 0.5f, cy + dH * 0.5f);
                        drawList->AddImage(ImTextureRef(static_cast<ImTextureID>(expandTex)), dmin, dmax);
                    }
                    if (captureSemantics) {
                        ctx->RecordSemanticItem("project_model_expand", ex ? "Collapse Model" : "Expand Model", true,
                                                itemSemanticId + ".expand", ex);
                    }
                    if (expandClicked) {
                        ExecuteEditorCommand("project.set_model_expanded",
                                             MakeTreeExpandedCommandArgument(item.path, !ex), "pointer");
                    }
                    ImGui::PopStyleVar();
                }
                ImGui::EndGroup();

                drawCellFeedback(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), thumbHovered, isSelected);
                if (thumbClicked && !hasDragPayload)
                    HandleItemClick(item, ctx);
                if (thumbRmb) {
                    const bool alreadySelected = m_selectedSet.find(*selectionKey) != m_selectedSet.end();
                    PublishSelectionIntent(alreadySelected ? m_selectedFiles : std::vector<std::string>{item.path},
                                           item.path);
                    requestedContextTarget = item.path;
                }
            } else {
                // Icon texture still uploading: keep the cell interactive and draw it next frame.
                ImGui::InvisibleButton("##ic", ImVec2(iconSize, iconSize));
                if (captureSemantics)
                    ctx->RecordSemanticItem("project_item", item.name, true, itemSemanticId, isSelected);
                const bool thumbHovered = ImGui::IsItemHovered();
                const bool thumbClicked =
                    thumbHovered && ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !hasDragPayload;
                const bool thumbRmb = ImGui::IsItemClicked(1);
                drawCellFeedback(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), thumbHovered, isSelected);
                if (thumbClicked && !hasDragPayload)
                    HandleItemClick(item, ctx);
                if (thumbRmb) {
                    const bool alreadySelected = m_selectedSet.find(*selectionKey) != m_selectedSet.end();
                    PublishSelectionIntent(alreadySelected ? m_selectedFiles : std::vector<std::string>{item.path},
                                           item.path);
                    requestedContextTarget = item.path;
                }
            }

            // Drag-drop source (must always run to detect drag start)
            RenderDragDropSource(ctx, item);

            // Drop targets (only when a drag is active)
            if (hasDragPayload && item.type == FileItem::Dir) {
                RenderFolderDropTarget(ctx, item.path);
            }

            // Label
            {
                // Drag/drop sources and the model expand strip can change the
                // last item. The filename always belongs to the original tile.
                float cellStartX = cellTopLeft.x - ImGui::GetWindowPos().x + ImGui::GetScrollX();
                RenderItemLabel(ctx, item, iconSize, cellStartX);
            }

            ImGui::PopID();
        }

        if (range.bottomSpacer > 0.0f) {
            ctx->TableNextRow();
            ctx->TableSetColumnIndex(0);
            ctx->Dummy(1.0f, range.bottomSpacer);
        }

        ctx->EndTable();
    }
    const auto gridTailStart = std::chrono::steady_clock::now();
    m_subGridItems += std::chrono::duration<double, std::milli>(gridTailStart - itemsStart).count();

    // Full-grid hierarchy drop target (covers entire FileGrid child window)
    if (hasHierarchyDragPayload) {
        ImGuiWindow *win = ImGui::GetCurrentWindow();
        if (ImGui::BeginDragDropTargetCustom(win->InnerRect, win->ID)) {
            uint64_t objId = 0;
            if (ctx->AcceptDragDropPayload(DRAG_TYPE_HIERARCHY_GO, &objId)) {
                ExecuteEditorCommand("prefab.save_as", MakePrefabSaveAsCommandArgument(objId, m_currentPath),
                                     "drag_drop");
            }
            ImGui::EndDragDropTarget();
        }
    }

    // Bottom empty area: click to deselect + accept hierarchy drops
    float remainH = ctx->GetContentRegionAvailHeight();
    if (remainH > 10.0f * dpi) {
        ctx->InvisibleButton("##drop_prefab_area", ctx->GetContentRegionAvailWidth(), remainH);
        if (captureSemantics) {
            ctx->RecordSemanticRect("project_background", "File Grid Background", ctx->GetItemRectMinX(),
                                    ctx->GetItemRectMinY(), ctx->GetItemRectMaxX() - ctx->GetItemRectMinX(),
                                    ctx->GetItemRectMaxY() - ctx->GetItemRectMinY(), true,
                                    "project.file_grid.background");
        }
        if (hasHierarchyDragPayload && ctx->BeginDragDropTarget()) {
            uint64_t objId = 0;
            if (ctx->AcceptDragDropPayload(DRAG_TYPE_HIERARCHY_GO, &objId)) {
                ExecuteEditorCommand("prefab.save_as", MakePrefabSaveAsCommandArgument(objId, m_currentPath),
                                     "drag_drop");
            }
            ctx->EndDragDropTarget();
        }
        if (ctx->IsItemClicked(0))
            PublishSelectionIntent({}, "");
        if (ctx->IsItemClicked(1))
            requestedBackgroundContext = true;
    } else if (captureSemantics && semanticBackgroundMax.x > semanticBackgroundMin.x &&
               semanticBackgroundMax.y > semanticBackgroundMin.y) {
        ctx->RecordSemanticRect("project_background", "File Grid Background", semanticBackgroundMin.x,
                                semanticBackgroundMin.y, semanticBackgroundMax.x - semanticBackgroundMin.x,
                                semanticBackgroundMax.y - semanticBackgroundMin.y, true,
                                "project.file_grid.background");
    }
    m_subGridTail +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gridTailStart).count();

    requestedBackgroundContext =
        requestedBackgroundContext ||
        (requestedContextTarget.empty() && ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
         ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !ImGui::IsAnyItemHovered());
    if (!requestedContextTarget.empty() || requestedBackgroundContext) {
        m_contextTargetPath = requestedContextTarget;
        m_contextRevealPath =
            requestedContextTarget.empty() ? m_currentPath : ResolveRealAssetPath(requestedContextTarget);
        m_contextCurrentPath = m_currentPath;
        ctx->OpenPopup("ProjectContextMenu");
    }

    if (!contextMenuRendered) {
        const auto contextStart = std::chrono::steady_clock::now();
        RenderContextMenu(ctx);
        m_subGridContext +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - contextStart).count();
    }
}

// Context menu

void ProjectPanel::RenderContextMenu(InxGUIContext *ctx)
{
    if (!ctx->BeginPopup("ProjectContextMenu")) {
        if (!ImGui::IsPopupOpen("ProjectContextMenu")) {
            m_contextTargetPath.clear();
            m_contextRevealPath.clear();
            m_contextCurrentPath.clear();
        }
        return;
    }
    if (renderContextMenu)
        renderContextMenu(ctx, m_contextTargetPath, m_contextRevealPath, m_contextCurrentPath);
    ctx->EndPopup();
}

void ProjectPanel::RenderDragDropSource(InxGUIContext *ctx, const FileItem &item)
{
    // Embedded model materials are browse-only (no drag — use a standalone .mat to assign).
    if (item.type != FileItem::Dir && item.type != FileItem::File && item.type != FileItem::SubMesh &&
        item.type != FileItem::SubTexture)
        return;

    // Defer payload lookup and formatting until ImGui starts a drag.
    if (!ctx->BeginDragDropSource(0))
        return;

    if (item.type == FileItem::Dir) {
        ctx->SetDragDropPayload(DRAG_TYPE_PROJECT_ITEM, item.path);
        ctx->Label("Folder: " + item.name);
        ctx->EndDragDropSource();
        return;
    }

    if (item.type == FileItem::SubMesh) {
        if (item.parentPath.empty()) {
            ctx->EndDragDropSource();
            return;
        }

        if (item.path.find(infernux::ModelMeshToken) != std::string::npos) {
            ctx->SetDragDropPayload("MODEL_FILE", item.path);
            ctx->Label("Mesh: " + item.name);
            ctx->EndDragDropSource();
            return;
        }

        // Embedded animation take (model.fbx::subanim:i) — drag as 3D clip, same as a .animclip3d file.
        // slotIndex >= 0 marks a real take row; overflow / placeholder rows use -1.
        if (item.path.find(kSubAnimToken) != std::string::npos && item.slotIndex >= 0) {
            auto &ddMap = GetDragDropMap();
            auto ddIt = ddMap.find(".animclip3d");
            if (ddIt != ddMap.end()) {
                ctx->SetDragDropPayload(ddIt->second.payloadType, item.path);
                ctx->Label(std::string(ddIt->second.label) + ": " + item.name);
            } else {
                ctx->SetDragDropPayload("ANIMCLIP3D_FILE", item.path);
                ctx->Label("3D AnimClip: " + item.name);
            }
            ctx->EndDragDropSource();
            return;
        }

        // Other embedded FBX sub-entries: parent model asset (GUID when possible).
        std::string ext = infernux::FromFsPath(fs::u8path(item.parentPath).extension());
        for (auto &c : ext)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        auto &gdMap = GetGuidDragDropMap();
        auto gdIt = gdMap.find(ext);

        if (gdIt != gdMap.end()) {
            std::string guid;
            if (getGuidFromPath)
                guid = getGuidFromPath(item.parentPath);
            else if (m_assetDatabase)
                guid = m_assetDatabase->GetGuidFromPath(item.parentPath);

            if (!guid.empty())
                ctx->SetDragDropPayload(gdIt->second.guidPayloadType, guid);
            else
                ctx->SetDragDropPayload(gdIt->second.pathPayloadType, item.parentPath);

            ctx->Label(std::string("Model") + ": " + item.name);
        } else {
            ctx->SetDragDropPayload(DRAG_TYPE_PROJECT_ITEM, item.parentPath);
            ctx->Label("Model: " + item.name);
        }

        ctx->EndDragDropSource();
        return;
    }

    // File type — resolve drag payload only when actually dragging
    auto &ddMap = GetDragDropMap();
    auto &gdMap = GetGuidDragDropMap();
    auto ddIt = ddMap.find(item.ext);
    auto gdIt = gdMap.find(item.ext);

    if (ddIt != ddMap.end()) {
        const char *pType = ddIt->second.payloadType;
        const char *labelPfx = ddIt->second.label;

        constexpr std::string_view kParticleScriptSuffix = ".particle.py";
        const bool isParticleScript =
            item.name.size() >= kParticleScriptSuffix.size() &&
            item.name.compare(item.name.size() - kParticleScriptSuffix.size(), kParticleScriptSuffix.size(),
                              kParticleScriptSuffix.data(), kParticleScriptSuffix.size()) == 0;
        if (item.ext == ".py" && isParticleScript) {
            pType = "PARTICLE_GRAPH_FILE";
            labelPfx = "Particle Script";
        }

        ctx->SetDragDropPayload(pType, item.path);
        ctx->Label(std::string(labelPfx) + ": " + item.name);
    } else if (gdIt != gdMap.end()) {
        std::string guid;
        if (getGuidFromPath)
            guid = getGuidFromPath(item.path);
        else if (m_assetDatabase)
            guid = m_assetDatabase->GetGuidFromPath(item.path);

        if (!guid.empty())
            ctx->SetDragDropPayload(gdIt->second.guidPayloadType, guid);
        else
            ctx->SetDragDropPayload(gdIt->second.pathPayloadType, item.path);

        ctx->Label(std::string(gdIt->second.label) + ": " + item.name);
    } else {
        ctx->SetDragDropPayload(DRAG_TYPE_PROJECT_ITEM, item.path);
        ctx->Label(item.name);
    }

    ctx->EndDragDropSource();
}

void ProjectPanel::RenderFolderDropTarget(InxGUIContext *ctx, const std::string &folderPath)
{
    ImGui::PushStyleColor(ImGuiCol_DragDropTarget, ImVec4(0, 0, 0, 0));
    if (ctx->BeginDragDropTarget()) {
        bool handled = false;
        uint64_t objId = 0;
        if (ctx->AcceptDragDropPayload(DRAG_TYPE_HIERARCHY_GO, &objId)) {
            ExecuteEditorCommand("prefab.save_as", MakePrefabSaveAsCommandArgument(objId, folderPath), "drag_drop");
            handled = true;
        }
        if (!handled) {
            auto &acceptTypes = GetMoveAcceptTypes();
            for (auto &dt : acceptTypes) {
                std::string payload;
                if (ctx->AcceptDragDropPayload(dt, &payload)) {
                    MoveProjectItemsToFolder(folderPath, dt, payload);
                    break;
                }
            }
        }
        ctx->EndDragDropTarget();
    }
    ImGui::PopStyleColor(1);
}

void ProjectPanel::RenderItemLabel(InxGUIContext *ctx, const FileItem &item, float iconSize, float cellStartX)
{
    if (!m_renamingPath.empty() && FilesystemPathKey(m_renamingPath) == FilesystemPathKey(item.path)) {
        if (m_renameFocusRequested) {
            ctx->SetKeyboardFocusHere();
            m_renameFocusRequested = false;
        }

        ctx->SetCursorPosX(cellStartX);
        ctx->SetNextItemWidth(iconSize);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));
        ctx->TextInput("##rename_" + item.path, m_renameBuf);
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
        ctx->RecordSemanticItem("text_input", "Name", true, "project.rename.input");

        if (m_renameSkipDeactivateFrames > 0)
            --m_renameSkipDeactivateFrames;

        if (ctx->IsKeyPressed(kKeyEnter))
            CommitRename();
        else if (m_renameSkipDeactivateFrames == 0 && ctx->IsItemDeactivated())
            CommitRename();
    } else {
        auto &entry = GetCachedItemLabel(ctx, item, iconSize);
        const float lineHeight = GetGridTextLineHeight(ctx);
        const float labelHeight = lineHeight * 2.0f;
        ctx->SetCursorPosX(cellStartX);
        const ImVec2 labelMin = ImGui::GetCursorScreenPos();
        ctx->InvisibleButton("##label_click", iconSize, labelHeight);

        const float textY = labelMin.y + std::max((lineHeight - ImGui::GetTextLineHeight()) * 0.5f, 0.0f);
        for (int line = 0; line < entry.lineCount; ++line)
            ImGui::GetWindowDrawList()->AddText(ImVec2(labelMin.x + entry.offsetX[line], textY + line * lineHeight),
                                                ImGui::GetColorU32(ImGuiCol_Text), entry.lines[line].c_str());
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", item.path.c_str());

        // The icon and its filename are one file item. Previously only the icon
        // received clicks, so a normal double-click on the filename did nothing.
        if (ImGui::IsItemHovered() && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            HandleItemClick(item, ctx);
    }
}

std::string ProjectPanel::MakeProjectFolderSemanticId(const std::string &path) const
{
    return "project.folder." + MakeProjectRelativeSemanticPath(path);
}

std::string ProjectPanel::MakeProjectItemSemanticId(const FileItem &item) const
{
    const char *prefix = item.type == FileItem::Dir ? "project.folder." : "project.asset.";
    return std::string(prefix) + MakeProjectRelativeSemanticPath(item.path);
}

std::string ProjectPanel::MakeProjectRelativeSemanticPath(const std::string &path) const
{
    const std::string realPath = ResolveRealAssetPath(path);
    const std::string virtualSuffix = path.substr(realPath.size());
    std::string relativePath;

    if (!m_rootPath.empty() && !realPath.empty()) {
        std::string candidate;
        if (infernux::TryMakeRelativeFilesystemPath(realPath, m_rootPath, candidate) && !candidate.empty())
            relativePath = std::move(candidate);
    }

    if (relativePath.empty() && !realPath.empty())
        relativePath = infernux::FromFsPath(fs::u8path(realPath).filename());
    if (relativePath.empty())
        relativePath = "unknown";

    return infernux::NormalizePortablePath(relativePath) + virtualSuffix;
}

} // namespace infernux
