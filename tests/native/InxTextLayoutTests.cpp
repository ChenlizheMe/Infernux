#include "ImGuiTestFont.h"
#include <function/renderer/gui/InxTextLayout.h>

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace
{
struct AllocationAudit
{
    ImGuiMemAllocFunc allocate;
    ImGuiMemFreeFunc free;
    void *context;
    std::unordered_set<void *> live;

    static void *Allocate(size_t size, void *user)
    {
        auto &audit = *static_cast<AllocationAudit *>(user);
        void *pointer = audit.allocate(size, audit.context);
        if (pointer)
            audit.live.insert(pointer);
        return pointer;
    }
    static void Free(void *pointer, void *user)
    {
        auto &audit = *static_cast<AllocationAudit *>(user);
        if (pointer)
            assert(audit.live.erase(pointer) == 1);
        audit.free(pointer, audit.context);
    }
};

// Independent glyph decoding/measurement is the draw oracle. The production
// renderer must consume layout advances without changing the resulting mesh.
void ReferenceDraw(ImDrawList &draw, const infernux::textlayout::TextLayoutResult &layout, float alignX, float alignY,
                   float spacing)
{
    for (size_t index = 0; index < layout.lines.size(); ++index) {
        const auto &line = layout.lines[index];
        const std::string normalized = infernux::text::NormalizeTextNFC(
            std::string_view(layout.text).substr(line.startOffset, line.endOffset - line.startOffset));
        const char *base = normalized.data(), *end = base + normalized.size();
        const float x = 7.25f + (220.f - line.width) * alignX;
        const float y =
            9.75f + (180.f - (layout.inkMaxY - layout.inkMinY)) * alignY - layout.inkMinY + index * layout.lineAdvance;
        const auto *baseBaked = layout.font->GetFontBaked(layout.fontSize);
        float baseline = baseBaked->Ascent * layout.fontSize / baseBaked->Size;
        for (const char *cursor = base; cursor < end;) {
            unsigned int codepoint = 0;
            const int consumed = ImTextCharFromUtf8(&codepoint, cursor, end);
            if (consumed <= 0)
                break;
            cursor += consumed;
            auto *font = infernux::textlayout::ResolveGlyphFont(layout, static_cast<ImWchar>(codepoint));
            const float size = layout.logicalFontSize * infernux::textlayout::ResolveEmRasterScale(font);
            const auto *baked = font->GetFontBaked(size);
            baseline = std::max(baseline, baked->Ascent * size / baked->Size);
        }
        int count = 0;
        double width = 0;
        for (const char *cursor = base; cursor < end;) {
            const char *start = cursor;
            unsigned int codepoint = 0;
            const int consumed = ImTextCharFromUtf8(&codepoint, cursor, end);
            if (consumed <= 0)
                break;
            cursor += consumed;
            if (codepoint == '\r' || codepoint == '\n')
                continue;
            auto *font = infernux::textlayout::ResolveGlyphFont(layout, static_cast<ImWchar>(codepoint));
            const float size = layout.logicalFontSize * infernux::textlayout::ResolveEmRasterScale(font);
            const float advance = font->CalcTextSizeA(size, FLT_MAX, 0, start, cursor).x;
            if (count++)
                width += spacing;
            const auto *baked = font->GetFontBaked(size);
            font->RenderChar(&draw, size, ImVec2(x + static_cast<float>(width), y + baseline - baked->Ascent * size / baked->Size),
                             IM_COL32_WHITE,
                             static_cast<ImWchar>(codepoint));
            width += advance;
        }
        assert(std::abs(width - line.width) < .002f);
    }
}

void WriteU16(unsigned char *target, uint16_t value)
{
    target[0] = static_cast<unsigned char>(value >> 8u);
    target[1] = static_cast<unsigned char>(value);
}

void WriteU32(unsigned char *target, uint32_t value)
{
    target[0] = static_cast<unsigned char>(value >> 24u);
    target[1] = static_cast<unsigned char>(value >> 16u);
    target[2] = static_cast<unsigned char>(value >> 8u);
    target[3] = static_cast<unsigned char>(value);
}

void CheckVisibleVerticalAlignment(const infernux::textlayout::TextLayoutParams &params)
{
    const auto layout = infernux::textlayout::LayoutText(params);
    ImDrawList draw(ImGui::GetDrawListSharedData());
    for (float alignment : {0.f, .5f, 1.f}) {
        draw._ResetForNewFrame();
        draw.PushTextureID(ImGui::GetIO().Fonts->TexRef);
        draw.PushClipRectFullScreen();
        infernux::textlayout::RenderTextBox(&draw, 0, 40, 240, 120, layout, IM_COL32_WHITE, .5f, alignment);
        assert(draw.VtxBuffer.Size > 0);
        float minY = FLT_MAX;
        float maxY = -FLT_MAX;
        for (const auto &vertex : draw.VtxBuffer) {
            minY = std::min(minY, vertex.pos.y);
            maxY = std::max(maxY, vertex.pos.y);
        }
        const float actualAnchor = minY + (maxY - minY) * alignment;
        const float expectedAnchor = 40 + 80 * alignment;
        std::cout << "TEXT_VERTICAL_ALIGNMENT text=" << params.text << " size=" << params.fontSize
                  << " alignment=" << alignment << " min=" << minY << " max=" << maxY
                  << " error=" << actualAnchor - expectedAnchor << std::endl;
        // RenderChar snaps origins to raster pixels; alignment must be within
        // one pixel, independently of the font's ascender/descender padding.
        assert(std::abs(actualAnchor - expectedAnchor) < 1.01f);
    }
}
} // namespace

int main()
{
    std::array<unsigned char, 128> font{};
    WriteU16(font.data() + 4u, 2u);

    unsigned char *headRecord = font.data() + 12u;
    WriteU32(headRecord, 0x68656164u);
    WriteU32(headRecord + 8u, 64u);
    WriteU32(headRecord + 12u, 20u);

    unsigned char *hheaRecord = font.data() + 28u;
    WriteU32(hheaRecord, 0x68686561u);
    WriteU32(hheaRecord + 8u, 96u);
    WriteU32(hheaRecord + 12u, 8u);

    WriteU16(font.data() + 64u + 18u, 1000u);
    WriteU16(font.data() + 96u + 4u, 1100u);
    WriteU16(font.data() + 96u + 6u, static_cast<uint16_t>(-400));

    const float scale = infernux::textlayout::ReadSfntEmRasterScale(font.data(), static_cast<int>(font.size()));
    assert(scale > 1.499f && scale < 1.501f);
    assert(infernux::textlayout::ReadSfntEmRasterScale(nullptr, 0) == 1.0f);

    AllocationAudit audit;
    ImGui::GetAllocatorFunctions(&audit.allocate, &audit.free, &audit.context);
    ImGui::SetAllocatorFunctions(AllocationAudit::Allocate, AllocationAudit::Free, &audit);
    ImGui::CreateContext();
    auto &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(1280, 720);
    io.DeltaTime = 1.f / 60;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    InstallImGuiTestFont();
    ImGui::NewFrame();
    {
        const std::string literal = "中e\xCC\x81<size=200%><br><noparse>A";
        const std::string source =
            "<color=#ff000080><noparse>" + literal + "</noparse><size=200%>尾</size><br>末</color>";
        const auto markup = infernux::text::ParseTextMarkup(source, 18.f);
        assert(markup.text == literal + "尾\n末");
        const size_t literalStart = source.find("中");
        for (size_t byte = 0; byte < literal.size(); ++byte) {
            assert(markup.sources[byte].start == literalStart + byte);
            assert(markup.sources[byte].end == literalStart + byte + 1);
        }
        const size_t tailStart = source.find("尾");
        const size_t newline = literal.size() + std::string("尾").size();
        assert(markup.sources[literal.size()].start == tailStart);
        assert(source.substr(markup.sources[newline].start,
                             markup.sources[newline].end - markup.sources[newline].start) == "<br>");
        infernux::textlayout::TextLayoutParams params{source, "", 18.f};
        params.richText = true;
        const auto parsed = infernux::textlayout::LayoutText(params);
        assert(parsed.displayText == markup.text && parsed.lines.size() == 2);
        assert(source.substr(parsed.characters[0].startOffset,
                             parsed.characters[0].endOffset - parsed.characters[0].startOffset) == "中");
        assert(source.substr(parsed.characters[1].startOffset,
                             parsed.characters[1].endOffset - parsed.characters[1].startOffset) == "e\xCC\x81");
        for (const auto &glyph : parsed.glyphs) {
            assert(glyph.logicalFontSize == (glyph.startOffset == tailStart ? 36.f : 18.f));
            assert((glyph.color == std::array<float, 4>{1, 0, 0, 128.f / 255.f}));
        }
        assert(parsed.glyphs[1].codepoint == 0xE9);
        const auto unclosed = infernux::text::ParseTextMarkup("<noparse><size=200%>中文<br>", 18.f);
        assert(unclosed.text == "<size=200%>中文<br>" && unclosed.styles[0].fontSize == 18.f);
    }
    std::vector<std::string> errors;
    auto &logger = infernux::InxLog::GetInstance();
    const size_t sink =
        logger.AddSink([&errors](infernux::LogLevel level, const char *, int, const std::string &message, bool) {
            if (level == infernux::LOG_ERROR)
                errors.push_back(message);
        });
    infernux::textlayout::ClearFontCache();
    constexpr const char *missingPath = "Z:/infernux-tests/font-that-does-not-exist.ttf";
    assert(infernux::textlayout::ResolveFont(missingPath) == nullptr);
    assert(infernux::textlayout::ResolveFont(missingPath) == nullptr);
    assert(errors.size() == 1u);
    assert(errors[0].find("does not exist") != std::string::npos);
    infernux::textlayout::TextLayoutParams fallbackParams{};
    fallbackParams.text = "fallback";
    fallbackParams.fontSize = 18.0f;
    fallbackParams.fallbackFontPaths = {missingPath};
    const auto missingFallback = infernux::textlayout::LayoutText(fallbackParams);
    assert(missingFallback.font == nullptr);
    assert(missingFallback.lines.empty());
    assert(errors.size() == 1u);
    fallbackParams.fallbackFontPaths = {""};
    const auto emptyFallback = infernux::textlayout::LayoutText(fallbackParams);
    assert(emptyFallback.font == nullptr);
    assert(errors.size() == 2u);
    const auto repeatedEmptyFallback = infernux::textlayout::LayoutText(fallbackParams);
    assert(repeatedEmptyFallback.font == nullptr);
    assert(errors.size() == 2u);

    const std::filesystem::path repositoryRoot =
        std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const std::string latinFont =
        infernux::FromFsPath(repositoryRoot / "external/imgui_for_infernux/misc/fonts/Roboto-Medium.ttf");
    const std::string cjkFont =
        infernux::FromFsPath(repositoryRoot / "python/infernux/resources/fonts/MapleMono-CN-Regular.ttf");
    assert(std::filesystem::exists(latinFont));
    assert(std::filesystem::exists(cjkFont));
    infernux::textlayout::TextLayoutParams explicitChain{};
    explicitChain.text = "A\xE4\xB8\xAD";
    explicitChain.fontPath = latinFont;
    explicitChain.fontSize = 32.0f;
    explicitChain.fallbackFontPaths = {cjkFont};
    const auto chainedLayout = infernux::textlayout::LayoutText(explicitChain);
    assert(chainedLayout.font != nullptr);
    assert(chainedLayout.fallbackFonts.size() == 1u);
    assert(infernux::textlayout::ResolveGlyphFont(chainedLayout, static_cast<ImWchar>('A')) == chainedLayout.font);
    assert(infernux::textlayout::ResolveGlyphFont(chainedLayout, static_cast<ImWchar>(0x4E2D)) ==
           chainedLayout.fallbackFonts[0]);
    assert(chainedLayout.totalWidth > 0.0f);
    // Editor draw-list text with no authored size must match ordinary ImGui
    // labels, including window scaling. ImGui sizes are already raster sizes;
    // treating them as authored em sizes enlarges Timeline's labels again.
    {
        using namespace infernux::textlayout;
        ImFont *previousDefault = DefaultFont();
        ImFont *editorFont = ResolveFont(cjkFont);
        SetDefaultFont(editorFont);
        ImGui::Begin("Inherited editor font");
        ImGui::PushFont(editorFont, 13.f);
        for (float windowScale : {1.f, 1.25f, 1.75f}) {
            ImGui::SetWindowFontScale(windowScale);
            for (const std::string label : {"0.40", "时间轴", "变换", "预览"}) {
                const auto layout = LayoutText({label});
                const float size = ImGui::GetFontSize();
                const auto expected = editorFont->CalcTextSizeA(size, FLT_MAX, 0.f, label.c_str());
                std::cout << "EDITOR_DEFAULT_TEXT label=" << label << " scale=" << windowScale
                          << " expected_size=" << size << " actual_size=" << layout.fontSize << std::endl;
                assert(std::abs(layout.fontSize - size) < .002f);
                assert(std::abs(layout.totalWidth - expected.x) < .002f);
                assert(std::abs(layout.totalHeight - expected.y) < .002f);
                for (const auto &glyph : layout.glyphs)
                    assert(std::abs(glyph.fontSize - size) < .002f);

                const auto authored = LayoutText({label, "", 18.f});
                assert(std::abs(authored.fontSize - 18.f * ResolveEmRasterScale(editorFont)) < .002f);
                assert(authored.logicalFontSize == 18.f);
            }
        }
        ImGui::SetWindowFontScale(1.f);
        ImGui::PopFont();
        ImGui::End();
        SetDefaultFont(previousDefault);
    }
    for (const auto &fontPath : {std::string(), latinFont, cjkFont}) {
        for (const auto &label :
             {std::string("Play"), std::string("Agyp"), std::string("开始游戏"), std::string("Play\nAgain")}) {
            for (float size : {18.f, 32.22f}) {
                auto params = explicitChain;
                params.fontPath = fontPath;
                params.text = label;
                params.fontSize = size;
                params.lineHeight = 1.2f;
                CheckVisibleVerticalAlignment(params);
            }
        }
    }
    {
        ImDrawList drawList(ImGui::GetDrawListSharedData());
        auto resetDraw = [&] {
            drawList._ResetForNewFrame();
            drawList.PushTextureID(io.Fonts->TexRef);
            drawList.PushClipRectFullScreen();
        };
        // CPU-only layout + glyph tessellation, not GPU or total frame time.
        for (bool fallback : {false, true}) {
            auto params = explicitChain;
            params.fontSize = 18;
            params.text = fallback ? "CPU / GPU - UI 041 / 中文文本换行测量" : "CPU / GPU - UI 041 / dynamic label";
            if (!fallback)
                params.fallbackFontPaths.clear();
            params.wrapWidth = 220;
            params.letterSpacing = .35f;
            std::vector<double> samples;
            for (int frame = 0; frame < 20; ++frame) {
                resetDraw();
                auto start = std::chrono::steady_clock::now();
                for (int label = 0; label < 1000; ++label) {
                    const auto layout = infernux::textlayout::LayoutText(params);
                    infernux::textlayout::RenderTextBox(&drawList, 0, 0, 220, 80, layout, IM_COL32_WHITE, .5f, .5f);
                }
                if (frame >= 4)
                    samples.push_back(
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                assert(drawList.VtxBuffer.Size > 0);
            }
            std::sort(samples.begin(), samples.end());
            std::cout << "TEXT_LAYOUT_BENCH fallback=" << fallback
                      << " labels=1000 p50_ms=" << samples[samples.size() / 2] << std::endl;
        }
        ImDrawList reference(ImGui::GetDrawListSharedData());
        auto resetReference = [&] {
            reference._ResetForNewFrame();
            reference.PushTextureID(io.Fonts->TexRef);
            reference.PushClipRectFullScreen();
        };
        const std::vector<std::string> strings{
            "",
            "\n",
            "\r\n",
            "\n\n",
            "abc\n",
            "a\r\nb\rc",
            " aa   bb cc ",
            "\t\t alpha\t beta\t",
            "longwordwithoutbreaks",
            "path/to-file.ext, next!",
            "英文字母 A 中文混排。下一行！",
            "a 中\r文  b\n\t末尾\n",
            "emoji \xF0\x9F\x98\x80",
            std::string("before\0after", 12),
            std::string(4096, ' ') + "after a long whitespace run",
        };
        try {
            auto invalid = explicitChain;
            invalid.text = std::string("broken \xE4\xB8", 9);
            infernux::textlayout::LayoutText(invalid);
            assert(false && "Malformed UTF-8 must fail at layout creation");
        } catch (const std::invalid_argument &) {
        }
        size_t cases = 0;
        for (const auto &text : strings) {
            for (float wrap : {0.f, 1.f, 23.f, 85.f, 220.f}) {
                for (float spacing : {-1.f, 0.f, .35f, 2.f}) {
                    for (float size : {12.f, 18.f, 32.f}) {
                        auto params = explicitChain;
                        params.text = text;
                        params.wrapWidth = wrap;
                        params.letterSpacing = spacing;
                        params.fontSize = size;
                        params.lineHeight = .75f;
                        const auto layout = infernux::textlayout::LayoutText(params);
                        assert(layout.font && layout.logicalFontSize == size);
                        float widest = 0;
                        for (const auto &line : layout.lines) {
                            assert(line.startOffset <= line.endOffset && line.endOffset <= text.size());
                            assert(line.glyphStart <= line.glyphEnd && line.glyphEnd <= layout.glyphs.size());
                            widest = std::max(widest, line.width);
                        }
                        assert(std::abs(layout.totalWidth - widest) < .002f);
                        if (!layout.lines.empty())
                            assert(std::abs(layout.totalHeight -
                                            (size + layout.lineAdvance * (layout.lines.size() - 1))) < .002f);
                        const float alignment = static_cast<float>(cases % 3) * .5f;
                        resetReference();
                        ReferenceDraw(reference, layout, alignment, 1 - alignment, spacing); // warm atlas
                        resetDraw();
                        infernux::textlayout::RenderTextBox(&drawList, 7.25f, 9.75f, 227.25f, 189.75f, layout,
                                                            IM_COL32_WHITE, alignment, 1 - alignment);
                        resetReference();
                        ReferenceDraw(reference, layout, alignment, 1 - alignment, spacing);
                        assert(drawList.VtxBuffer.Size == reference.VtxBuffer.Size);
                        assert(drawList.IdxBuffer.Size == reference.IdxBuffer.Size);
                        for (int vertex = 0; vertex < drawList.VtxBuffer.Size; ++vertex) {
                            const auto &actual = drawList.VtxBuffer[vertex];
                            const auto &expected = reference.VtxBuffer[vertex];
                            if (std::abs(actual.pos.x - expected.pos.x) >= .002f ||
                                std::abs(actual.pos.y - expected.pos.y) >= .002f)
                                std::cerr << "TEXT_GEOMETRY_MISMATCH case=" << cases << " text=" << text
                                          << " wrap=" << wrap << " spacing=" << spacing << " size=" << size
                                          << " vertex=" << vertex << " actual=" << actual.pos.x << ',' << actual.pos.y
                                          << " expected=" << expected.pos.x << ',' << expected.pos.y << std::endl;
                            assert(std::abs(actual.pos.x - expected.pos.x) < .002f);
                            assert(std::abs(actual.pos.y - expected.pos.y) < .002f);
                            assert(actual.uv.x == expected.uv.x && actual.uv.y == expected.uv.y);
                            assert(actual.col == expected.col);
                        }
                        ++cases;
                    }
                }
            }
        }
        std::cout << "TEXT_LAYOUT_GEOMETRY_EQUIVALENCE cases=" << cases << std::endl;

        {
            const std::vector<std::string> streamChunks = {
                "Hello ", "streaming ", "world, ", "中文增量排版测试：",
                "第一行自动折行 ", "next line\n", "explicit break ", "and final token!"
            };
            for (float wrap : {0.f, 95.f, 180.f}) {
                auto params = explicitChain;
                params.fontSize = 18.f;
                params.wrapWidth = wrap;
                params.letterSpacing = 0.25f;
                params.lineHeight = 1.15f;
                params.text.clear();
                infernux::textlayout::TextLayoutResult prev =
                    infernux::textlayout::LayoutTextIncremental(params, nullptr);
                for (const auto &chunk : streamChunks) {
                    params.text += chunk;
                    const auto inc = infernux::textlayout::LayoutTextIncremental(params, &prev);
                    const auto full = infernux::textlayout::LayoutText(params);
                    assert(inc.lines.size() == full.lines.size());
                    assert(inc.glyphs.size() == full.glyphs.size());
                    assert(inc.characters.size() == full.characters.size());
                    assert(std::abs(inc.totalWidth - full.totalWidth) < .002f);
                    assert(std::abs(inc.totalHeight - full.totalHeight) < .002f);
                    for (size_t li = 0; li < inc.lines.size(); ++li) {
                        assert(inc.lines[li].startOffset == full.lines[li].startOffset);
                        assert(inc.lines[li].endOffset == full.lines[li].endOffset);
                        assert(inc.lines[li].glyphStart == full.lines[li].glyphStart);
                        assert(inc.lines[li].glyphEnd == full.lines[li].glyphEnd);
                        assert(std::abs(inc.lines[li].width - full.lines[li].width) < .002f);
                    }
                    for (size_t gi = 0; gi < inc.glyphs.size(); ++gi) {
                        assert(inc.glyphs[gi].codepoint == full.glyphs[gi].codepoint);
                        assert(inc.glyphs[gi].line == full.glyphs[gi].line);
                        assert(std::abs(inc.glyphs[gi].originX - full.glyphs[gi].originX) < .002f);
                        assert(std::abs(inc.glyphs[gi].originY - full.glyphs[gi].originY) < .002f);
                    }
                    prev = inc;
                }
                params.text = "Mutated prefix: " + params.text;
                const auto fallbackInc = infernux::textlayout::LayoutTextIncremental(params, &prev);
                const auto fallbackFull = infernux::textlayout::LayoutText(params);
                assert(fallbackInc.glyphs.size() == fallbackFull.glyphs.size());
                assert(std::abs(fallbackInc.totalWidth - fallbackFull.totalWidth) < .002f);
            }
            std::cout << "TEXT_LAYOUT_INCREMENTAL_EQUIVALENCE=passed" << std::endl;
        }
    } // Draw-list storage is released before the atlas/context.

    const int fontCount = io.Fonts->Fonts.Size;
    const auto oldDirectory = std::filesystem::current_path();
    std::filesystem::current_path(infernux::ToFsPath(latinFont).parent_path());
    assert(infernux::textlayout::ResolveFont("Roboto-Medium.ttf") == chainedLayout.font);
    assert(infernux::textlayout::ResolveFont("./Roboto-Medium.ttf") == chainedLayout.font);
    std::filesystem::current_path(infernux::ToFsPath(cjkFont).parent_path());
    assert(infernux::textlayout::ResolveFont("Roboto-Medium.ttf") == nullptr);
    assert(infernux::textlayout::ResolveFont("MapleMono-CN-Regular.ttf") == chainedLayout.fallbackFonts[0]);
    std::filesystem::current_path(oldDirectory);
    assert(io.Fonts->Fonts.Size == fontCount);
    ImGui::EndFrame();
    {
        using namespace infernux::textlayout;
        TextLayoutParams title{"大.远.征", cjkFont, 176.0f};
        title.letterSpacing = 18.0f;
        const auto punctuation = LayoutText({".", cjkFont, 176.0f});
        assert(punctuation.GlyphsReady());

        // Restrict the current bake to the resident punctuation. A layout
        // made while source glyphs are unavailable must not survive recovery.
        io.Fonts->Locked = true;
        const auto unavailable = LayoutText(title);
        io.Fonts->Locked = false;
        const auto recovered = LayoutText(title);
        assert(!unavailable.GlyphsReady() && unavailable.lines.empty());
        assert(recovered.GlyphsReady() && recovered.lines.size() == 1);
        assert(recovered.glyphs.size() == 5);
        for (size_t index : {0u, 2u, 4u})
            assert(recovered.glyphs[index].visible && recovered.glyphs[index].advance > 100.0f);
        assert(recovered.glyphs[2].originX > 200.0f && recovered.glyphs[4].originX > 400.0f);

        ImDrawList draw(ImGui::GetDrawListSharedData());
        draw._ResetForNewFrame();
        draw.PushClipRectFullScreen();
        draw.PushTextureID(io.Fonts->TexRef);
        RenderTextBox(&draw, 0, 0, 1100, 280, unavailable, IM_COL32_WHITE, 0.5f, 0.5f);
        assert(draw.VtxBuffer.empty());
        RenderTextBox(&draw, 0, 0, 1100, 280, recovered, IM_COL32_WHITE, 0.5f, 0.5f);
        assert(draw.VtxBuffer.Size == 20);
        std::cout << "TEXT_ATLAS_MISS_RECOVERY glyphs=5 width=" << recovered.totalWidth << "\n";

        // A locked atlas must not substitute a smaller resident bake (e.g. 31px)
        // and cache its scaled metrics for a cold larger request (e.g. 192px).
        TextLayoutParams smallTitle{"大.远.征", cjkFont, 31.0f};
        assert(LayoutText(smallTitle).GlyphsReady());
        TextLayoutParams unbakedLarge{"大.远.征", cjkFont, 192.0f};
        unbakedLarge.letterSpacing = 18.0f;
        io.Fonts->Locked = true;
        const auto &lockedSubstitute = LayoutTextCached(unbakedLarge);
        assert(!lockedSubstitute.GlyphsReady() && lockedSubstitute.lines.empty());
        io.Fonts->Locked = false;
        const auto &exactLarge = LayoutTextCached(unbakedLarge);
        assert(exactLarge.GlyphsReady() && exactLarge.lines.size() == 1);
        assert(exactLarge.glyphs[2].originX > 220.0f && exactLarge.glyphs[4].originX > 440.0f);

        // If a transient pack failure previously stamped NOT_FOUND into an
        // existing bake for a valid font glyph, subsequent layout must clear
        // that stamp and recover real metrics once the atlas is unlocked.
        TextLayoutParams poisonedParams{"门多萨家族", cjkFont, 148.0f};
        ImFont *resolvedCjk = ResolveFont(cjkFont);
        assert(resolvedCjk != nullptr);
        ImFontBaked *poisonedBake = resolvedCjk->GetFontBaked(148.0f * ResolveEmRasterScale(resolvedCjk));
        assert(poisonedBake != nullptr);
        io.Fonts->Builder->LockDisableResize = true;
        io.Fonts->Locked = true;
        (void)poisonedBake->FindGlyph(static_cast<ImWchar>(0x591Au)); // '多'
        io.Fonts->Locked = false;
        io.Fonts->Builder->LockDisableResize = false;
        // Force NOT_FOUND sentinel as produced by a failed pack inside FindGlyph.
        if (static_cast<size_t>(0x591Au) < static_cast<size_t>(poisonedBake->IndexLookup.Size)) {
            poisonedBake->IndexLookup.Data[0x591Au] = static_cast<ImU16>(-2);
            poisonedBake->IndexAdvanceX.Data[0x591Au] = poisonedBake->FallbackAdvanceX;
        }
        const auto unpoisoned = LayoutText(poisonedParams);
        assert(unpoisoned.GlyphsReady() && unpoisoned.glyphs.size() == 5);
        for (const auto &g : unpoisoned.glyphs)
            assert(g.visible && g.advance > 90.0f);
    }
    {
        using namespace infernux::textlayout;
        TextLayoutParams params{"\xEF\xA3\xBF\xEF\xA3\xBF" "A", latinFont, 168.f};
        const auto cold = LayoutText(params);
        const auto warm = LayoutText(params);
        if (cold.glyphs.size() != 3 || cold.glyphs[0].advance <= 0.0f ||
            cold.glyphs[0].advance != cold.glyphs[1].advance ||
            cold.glyphs[2].originX != warm.glyphs[2].originX)
            throw std::runtime_error("A cold missing glyph must reserve the same space as its rendered fallback");
        std::cout << "TEXT_COLD_FALLBACK advance=" << cold.glyphs[0].advance << "\n";
    }
    {
        using namespace infernux::textlayout;
        const auto layout = LayoutText({"Atlas", latinFont, 27.f});
        ImDrawList draw(ImGui::GetDrawListSharedData());
        draw._ResetForNewFrame();
        draw.PushClipRectFullScreen();
        auto &atlas = *io.Fonts;
        const auto original = atlas.TexRef;
        draw.PushTextureID(original);
        draw.AddRectFilled({0, 0}, {10, 10}, IM_COL32_WHITE);
        // Game UI can record outside the ImGui frame. Atlas replacement then
        // leaves the previously recorded draw list on its original texture.
        ImFontAtlasTextureRepack(&atlas, atlas.TexData->Width * 2, atlas.TexData->Height);
        if (atlas.TexRef == original)
            throw std::runtime_error("The atlas fixture did not replace the texture");
        RenderTextBox(&draw, 20, 0, 300, 100, layout, IM_COL32_WHITE, 0, 0);
        if (draw.CmdBuffer.Size < 2 || draw.CmdBuffer[0].TexRef != original ||
            draw.CmdBuffer[0].ElemCount != 6 ||
            draw.CmdBuffer[1].TexRef != atlas.TexRef || draw.CmdBuffer[1].ElemCount != 30)
            throw std::runtime_error("Text must use the atlas that owns its current glyph UVs");
        std::cout << "TEXT_ATLAS_REPLACEMENT retained_original=1 current_glyphs=5\n";
    }
    {
        using namespace infernux::textlayout;
        const auto folder =
            std::filesystem::temp_directory_path() /
            ("inx-font-reload-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(folder);
        const auto path = folder / "Shared.ttf";
        const auto cousin = repositoryRoot / "external/imgui_for_infernux/misc/fonts/Cousine-Regular.ttf";
        assert(ResolveFont(infernux::FromFsPath(path)) == nullptr);
        std::filesystem::copy_file(latinFont, path);
        assert(InvalidateFontPath(infernux::FromFsPath(path)));
        TextLayoutParams params{};
        params.text = "WWWWWWiiiiii";
        params.fontPath = infernux::FromFsPath(path);
        params.fontSize = 24;
        const auto original = LayoutText(params);
        assert(original.font);
        const int retainedCount = io.Fonts->Fonts.Size;
        auto *unaffected = ResolveFont(latinFont);
        for (int iteration = 0; iteration < 20; ++iteration) {
            const auto old = LayoutText(params);
            const auto source = iteration % 2 == 0 ? cousin : infernux::ToFsPath(latinFont);
            std::filesystem::copy_file(source, path, std::filesystem::copy_options::overwrite_existing);
            const auto epoch = FontCacheGeneration();
            assert(InvalidateFontPath(infernux::FromFsPath(folder / "." / "Shared.ttf")));
            assert(FontCacheGeneration() == epoch + 1);
            const auto changed = LayoutText(params);
            assert(changed.font != old.font && std::abs(changed.totalWidth - old.totalWidth) > 5.f);
            assert(old.font->OwnerAtlas == io.Fonts && !old.font->Sources.empty());
            assert(ResolveFont(latinFont) == unaffected);
            assert(GetRetiredFonts().size() == 1);
            CollectRetiredFonts(); // No GPU in this isolated ImGui fixture.
            assert(GetRetiredFonts().empty());
            assert(io.Fonts->Fonts.Size == retainedCount);
        }
        const auto epoch = FontCacheGeneration();
        assert(!InvalidateFontPath(infernux::FromFsPath(folder / "NeverUsed.ttf")));
        assert(FontCacheGeneration() == epoch);
        std::filesystem::remove(path);
        assert(InvalidateFontPath(infernux::FromFsPath(path)));
        assert(ResolveFont(infernux::FromFsPath(path)) == nullptr);
        CollectRetiredFonts();
        std::filesystem::copy_file(cousin, path);
        assert(InvalidateFontPath(infernux::FromFsPath(path)));
        assert(ResolveFont(infernux::FromFsPath(path)));
        assert(InvalidateFontPath(infernux::FromFsPath(path)));
        CollectRetiredFonts();
        std::filesystem::remove_all(folder);
        std::cout << "FONT_RELOAD_LIFETIME cycles=20 missing_restore=passed unrelated_face=stable\n";
    }
    infernux::textlayout::ClearFontCache();
    assert(infernux::textlayout::GetFontCache().empty());
    assert(infernux::textlayout::GetMissingFonts().empty());
    io.Fonts->Clear();
    InstallImGuiTestFont();
    ImGui::NewFrame();
    const auto reloaded = infernux::textlayout::LayoutText(explicitChain);
    assert(reloaded.font && reloaded.fallbackFonts.size() == 1);
    assert(std::abs(reloaded.totalWidth - chainedLayout.totalWidth) < .002f);
    assert(reloaded.totalHeight == chainedLayout.totalHeight);
    ImGui::EndFrame();
    logger.RemoveSink(sink);
    infernux::textlayout::ClearFontCache();
    ImGui::DestroyContext();
    assert(audit.live.empty());
    ImGui::SetAllocatorFunctions(audit.allocate, audit.free, audit.context);
    return 0;
}
