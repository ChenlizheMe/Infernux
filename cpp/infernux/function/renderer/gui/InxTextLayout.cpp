#include "InxTextLayout.h"

#include <cstring>
#include <stdexcept>

namespace infernux::textlayout
{
namespace
{
uint64_t HashMix(uint64_t h, const void *bytes, size_t len) noexcept
{
    const auto *p = static_cast<const unsigned char *>(bytes);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T> uint64_t HashValue(uint64_t h, const T &value) noexcept
{
    return HashMix(h, &value, sizeof(T));
}

struct CachedLayoutEntry
{
    uint64_t hash = 0;
    uint64_t lastUsed = 0;
    uint64_t fontGeneration = 0;
    const ImGuiContext *imguiContext = nullptr;
    ImFont *primaryFont = nullptr;
    ImFontAtlas *ownerAtlas = nullptr;
    float lineFontSize = 0.0f;
    float wrapWidth = 0.0f;
    float lineHeight = 1.0f;
    float letterSpacing = 0.0f;
    bool explicitFontSize = false;
    bool richText = false;
    std::vector<std::string> fallbackFontPaths;
    std::string text;
    std::shared_ptr<TextLayoutResult> result;
};

struct LayoutResultCache
{
    static constexpr size_t kSets = 128;
    static constexpr size_t kWays = 4;
    std::array<std::array<CachedLayoutEntry, kWays>, kSets> sets{};
    uint64_t clock = 0;
};

LayoutResultCache &GetLayoutResultCache()
{
    detail::AssertMainThread();
    static LayoutResultCache cache;
    return cache;
}

TextLayoutResult ComputeTextLayout(const TextLayoutParams &params, ImFont *resolvedPrimaryFont, float lineFontSize)
{
    TextLayoutResult result{};
    result.text = params.text;
    result.font = resolvedPrimaryFont;
    const float rasterScale = ResolveEmRasterScale(result.font);
    const float logicalFontSize = params.fontSize > 0.0f ? lineFontSize : lineFontSize / rasterScale;
    result.logicalFontSize = logicalFontSize;
    result.fontSize = params.fontSize > 0.0f ? lineFontSize * rasterScale : lineFontSize;
    result.baseLineHeight = lineFontSize;
    result.lineAdvance = result.baseLineHeight * std::max(params.lineHeight, 0.1f);
    text::MarkupText markup;
    if (params.richText) {
        markup = text::ParseTextMarkup(result.text, logicalFontSize);
        result.displayText = std::move(markup.text);
        result.styles = std::move(markup.styles);
    } else {
        result.displayText = result.text;
        result.styles.push_back({0, result.text.size(), logicalFontSize});
    }
    bool pureAscii = true;
    for (unsigned char ch : result.displayText) {
        if (ch >= 0x80u) {
            pureAscii = false;
            break;
        }
    }
    std::string normalizedStorage;
    const std::string &renderText =
        pureAscii ? result.displayText : (normalizedStorage = text::NormalizeTextNFC(result.displayText));
    result.segments = text::SegmentText(renderText);
    std::vector<text::SourceRange> composedSources;
    if (renderText != result.displayText) {
        const auto sourceSegments = text::SegmentText(result.displayText);
        composedSources.resize(renderText.size());
        // NFC preserves grapheme boundaries. Only changed clusters share a
        // source range; unaffected glyphs retain their exact byte offsets.
        for (size_t index = 0; index < result.segments.characters.size(); ++index) {
            const auto &source = sourceSegments.characters[index];
            const auto &target = result.segments.characters[index];
            const bool unchanged = result.displayText.compare(source.start, source.end - source.start, renderText,
                                                              target.start, target.end - target.start) == 0;
            for (size_t byte = target.start; byte < target.end; ++byte) {
                const size_t start = unchanged ? source.start + byte - target.start : source.start;
                composedSources[byte] = {start, unchanged ? start + 1 : source.end};
            }
        }
    }
    result.characters.reserve(result.segments.characters.size());
    for (const auto &character : result.segments.characters)
        result.characters.push_back({character.start, character.end, 0, 0, 0, character.word, character.whitespace});

    if (result.font != nullptr) {
        result.fallbackFonts.reserve(params.fallbackFontPaths.size());
        for (const std::string &path : params.fallbackFontPaths) {
            if (path.empty()) {
                auto &missingFonts = GetMissingFonts();
                if (missingFonts.insert("<empty-fallback-font>").second)
                    INXLOG_ERROR("UIText fallback font paths must not contain an empty entry");
                result.font = nullptr;
                result.fallbackFonts.clear();
                result.fallbackFontSizes.clear();
                break;
            }
            ImFont *font = ResolveFont(path);
            if (font == nullptr) {
                result.font = nullptr;
                result.fallbackFonts.clear();
                result.fallbackFontSizes.clear();
                break;
            }
            result.fallbackFonts.push_back(font);
            result.fallbackFontSizes.push_back(logicalFontSize * ResolveEmRasterScale(font));
        }
    }

    if (result.font == nullptr || result.displayText.empty())
        return result;

    const float wrapWidth = params.wrapWidth > 0.0f ? params.wrapWidth : 0.0f;
    const float letterSpacing = params.letterSpacing;
    const char *textBegin = renderText.c_str();
    const char *textEnd = textBegin + renderText.size();
    const char *lineStart = textBegin;
    const char *cursor = textBegin;
    bool endedWithNewline = false;

    // Round at published layout coordinates, not once per glyph. Equal font
    // cells must reach the same column regardless of their character count.
    double lineWidth = 0.0;
    double characterStartWidth = 0.0;
    int glyphCount = 0;
    size_t lastCharacter = text::NoWord;
    const char *lastBreak = nullptr;
    const char *resumeAfterBreak = nullptr;
    double widthAtBreak = 0.0;
    size_t glyphCursor = 0;
    const char *spaceRunEnd = textBegin;
    size_t styleIndex = 0;

    // Measure once before wrapping, including whitespace that a soft break
    // may skip. Glyph indices then always address the same source codepoint.
    result.glyphs.reserve(result.segments.codepoints.size());
    bool glyphsReady = true;
    for (const auto &codepointInfo : result.segments.codepoints) {
        const uint32_t codepoint = codepointInfo.value;
        const size_t consumed = codepointInfo.end - codepointInfo.start;
        TextGlyph glyph{};
        glyph.startOffset = codepointInfo.start;
        glyph.endOffset = glyph.startOffset + consumed;
        glyph.codepoint = codepoint;
        glyph.character = codepointInfo.character;
        const size_t styleOffset =
            composedSources.empty() ? glyph.startOffset : composedSources[glyph.startOffset].start;
        while (styleIndex + 1 < result.styles.size() && result.styles[styleIndex + 1].start <= styleOffset)
            ++styleIndex;
        const auto &style = result.styles[styleIndex];
        glyph.logicalFontSize = style.fontSize;
        glyph.color = style.color;
        if (!result.segments.characters[glyph.character].newline) {
            const auto rasterCodepoint =
                static_cast<ImWchar>(codepoint <= IM_UNICODE_CODEPOINT_MAX ? codepoint : IM_UNICODE_CODEPOINT_INVALID);
            glyph.font = ResolveGlyphFont(result, rasterCodepoint, &glyph.useFallback);
            glyph.fontSize = ResolveGlyphRasterSize(result, glyph.font) * style.fontSize / logicalFontSize;
            auto *baked = glyph.font->GetFontBaked(glyph.fontSize);
            const bool exactBake = baked != nullptr && IsExactFontBake(*glyph.font, *baked, glyph.fontSize);
            const auto *quad = exactBake ? FindLayoutGlyph(glyph, *baked, rasterCodepoint) : nullptr;
            if (!quad) {
                glyphsReady = false;
                result.glyphs.push_back(glyph);
                continue;
            }
            const float scale = glyph.fontSize / baked->Size;
            glyph.baseline = baked->Ascent * scale;
            // Use the same glyph (including fallback) that will actually be drawn.
            glyph.advance = quad->AdvanceX * scale;
            if (quad->Visible) {
                glyph.inkMinY = quad->Y0 * scale;
                glyph.inkMaxY = quad->Y1 * scale;
                glyph.bounds = {quad->X0 * scale, quad->Y0 * scale, quad->X1 * scale, quad->Y1 * scale};
                glyph.visible = true;
            }
        }
        result.glyphs.push_back(glyph);
    }
    if (!glyphsReady)
        return result;
    while (cursor < textEnd) {
        const char *charStart = cursor;
        const TextGlyph &glyph = result.glyphs[glyphCursor++];
        const uint32_t codepoint = glyph.codepoint;
        cursor = textBegin + glyph.endOffset;

        const auto &character = result.segments.characters[glyph.character];
        if (codepoint == '\r' && glyphCursor < character.codepointEnd)
            continue;

        if (character.newline) {
            PushLine(result, textBegin, lineStart, charStart, lineWidth);
            lineStart = cursor;
            lineWidth = 0.0f;
            glyphCount = 0;
            lastCharacter = text::NoWord;
            lastBreak = nullptr;
            resumeAfterBreak = nullptr;
            widthAtBreak = 0.0f;
            endedWithNewline = true;
            continue;
        }

        endedWithNewline = false;

        const float glyphWidth = glyph.advance;
        const bool newCharacter = glyph.character != lastCharacter;
        const float spacing = glyphCount > 0 && newCharacter ? letterSpacing : 0.0f;
        const double nextWidth = lineWidth + spacing + glyphWidth;

        if (wrapWidth > 0.0f && glyphCount > 0 && newCharacter && static_cast<float>(nextWidth) > wrapWidth) {
            if (lastBreak != nullptr && lastBreak > lineStart) {
                PushLine(result, textBegin, lineStart, lastBreak, widthAtBreak);
                lineStart = resumeAfterBreak != nullptr ? resumeAfterBreak : lastBreak;
                cursor = lineStart;
            } else {
                PushLine(result, textBegin, lineStart, charStart, lineWidth);
                lineStart = charStart;
                cursor = charStart;
            }
            glyphCursor = GlyphIndexAt(result, static_cast<size_t>(cursor - textBegin));
            lineWidth = 0.0f;
            glyphCount = 0;
            lastCharacter = text::NoWord;
            lastBreak = nullptr;
            resumeAfterBreak = nullptr;
            widthAtBreak = 0.0f;
            continue;
        }

        if (newCharacter)
            characterStartWidth = lineWidth;
        lineWidth = nextWidth;
        ++glyphCount;
        lastCharacter = glyph.character;

        if (glyphCursor != character.codepointEnd)
            continue;
        if (character.whitespace) {
            if (cursor > spaceRunEnd) {
                spaceRunEnd = cursor;
                while (spaceRunEnd < textEnd && (*spaceRunEnd == ' ' || *spaceRunEnd == '\t'))
                    ++spaceRunEnd;
            }
            lastBreak = textBegin + character.start;
            resumeAfterBreak = spaceRunEnd;
            widthAtBreak = characterStartWidth;
        } else if (IsBreakAfterChar(result.segments.codepoints[character.codepointStart].value)) {
            lastBreak = cursor;
            resumeAfterBreak = cursor;
            widthAtBreak = lineWidth;
        }
    }

    if (lineStart < textEnd)
        PushLine(result, textBegin, lineStart, textEnd, lineWidth);
    else if (endedWithNewline)
        PushLine(result, textBegin, textEnd, textEnd, 0.0f);

    if (!result.lines.empty()) {
        // Logical line height still owns wrapping, intrinsic size and spacing.
        // Align the rendered content using the same glyph rectangles RenderChar
        // consumes, so font ascent padding does not shift every label downward.
        result.inkMinY = FLT_MAX;
        result.inkMaxY = -FLT_MAX;
        float lineY = 0.0f;
        const auto *baseBaked = result.font->GetFontBaked(result.fontSize);
        const float baseBaseline = baseBaked->Ascent * result.fontSize / baseBaked->Size;
        for (auto &line : result.lines) {
            line.y = lineY;
            line.height = result.baseLineHeight;
            float baseline = baseBaseline;
            for (size_t glyphIndex = line.glyphStart; glyphIndex < line.glyphEnd; ++glyphIndex) {
                const auto &glyph = result.glyphs[glyphIndex];
                line.height = std::max(line.height, glyph.logicalFontSize);
                baseline = std::max(baseline, glyph.baseline);
            }
            bool visible = false;
            double cursorX = 0.0;
            size_t lastCharacter = text::NoWord;
            for (size_t glyphIndex = line.glyphStart; glyphIndex < line.glyphEnd; ++glyphIndex) {
                auto &glyph = result.glyphs[glyphIndex];
                if (lastCharacter != text::NoWord && glyph.character != lastCharacter)
                    cursorX += letterSpacing;
                glyph.line = static_cast<size_t>(&line - result.lines.data());
                glyph.originX = static_cast<float>(cursorX);
                glyph.originY = lineY + baseline - glyph.baseline;
                if (glyph.visible) {
                    glyph.bounds[0] += glyph.originX;
                    glyph.bounds[1] += glyph.originY;
                    glyph.bounds[2] += glyph.originX;
                    glyph.bounds[3] += glyph.originY;
                } else {
                    glyph.bounds = {glyph.originX, lineY, static_cast<float>(cursorX + glyph.advance),
                                    lineY + line.height};
                }
                cursorX += glyph.advance;
                lastCharacter = glyph.character;
                if (!glyph.visible)
                    continue;
                result.inkMinY = std::min(result.inkMinY, glyph.originY + glyph.inkMinY);
                result.inkMaxY = std::max(result.inkMaxY, glyph.originY + glyph.inkMaxY);
                visible = true;
            }
            if (!visible) {
                // Preserve intentional blank/whitespace lines in the block.
                result.inkMinY = std::min(result.inkMinY, lineY);
                result.inkMaxY = std::max(result.inkMaxY, lineY + line.height);
            }
            lineY += line.height * std::max(params.lineHeight, 0.1f);
        }
        result.totalHeight = result.lines.back().y + result.lines.back().height;
        size_t lineIndex = 0;
        for (size_t index = 0; index < result.characters.size(); ++index) {
            auto &character = result.characters[index];
            const auto &segment = result.segments.characters[index];
            while (lineIndex + 1 < result.lines.size() && result.lines[lineIndex + 1].startOffset <= segment.start)
                ++lineIndex;
            character.line = lineIndex;
            character.glyphStart = segment.codepointStart;
            character.glyphEnd = segment.codepointEnd;
            const float lineY = result.lines[lineIndex].y;
            character.bounds = {result.lines[lineIndex].width, lineY, result.lines[lineIndex].width,
                                lineY + result.lines[lineIndex].height};
            bool initialized = false;
            for (size_t glyphIndex = character.glyphStart; glyphIndex < character.glyphEnd; ++glyphIndex) {
                const auto &glyph = result.glyphs[glyphIndex];
                if (glyph.line != lineIndex)
                    continue;
                if (!initialized) {
                    character.bounds = glyph.bounds;
                    initialized = true;
                } else {
                    character.bounds[0] = std::min(character.bounds[0], glyph.bounds[0]);
                    character.bounds[1] = std::min(character.bounds[1], glyph.bounds[1]);
                    character.bounds[2] = std::max(character.bounds[2], glyph.bounds[2]);
                    character.bounds[3] = std::max(character.bounds[3], glyph.bounds[3]);
                }
            }
        }
    }

    if (params.richText || !composedSources.empty()) {
        const auto mapRange = [](size_t &start, size_t &end, const std::vector<text::SourceRange> &sources) {
            if (sources.empty())
                return;
            const size_t mappedEnd = end > start              ? sources[end - 1].end
                                     : start < sources.size() ? sources[start].start
                                                              : sources.back().end;
            start = start < sources.size() ? sources[start].start : mappedEnd;
            end = mappedEnd;
        };
        const auto sourceRange = [&](size_t &start, size_t &end) {
            mapRange(start, end, composedSources);
            mapRange(start, end, markup.sources);
        };
        for (auto &glyph : result.glyphs)
            sourceRange(glyph.startOffset, glyph.endOffset);
        for (auto &character : result.characters)
            sourceRange(character.startOffset, character.endOffset);
        for (auto &line : result.lines)
            sourceRange(line.startOffset, line.endOffset);
        for (auto &style : result.styles)
            mapRange(style.start, style.end, markup.sources);
    }

    return result;
}
} // namespace

const TextLayoutResult &LayoutTextCached(const TextLayoutParams &params)
{
    auto &cache = GetLayoutResultCache();
    static std::shared_ptr<TextLayoutResult> s_pinnedResult;

    const ImGuiContext *ctx = ImGui::GetCurrentContext();
    ImFont *primaryFont = params.fontOverride != nullptr ? params.fontOverride : ResolveFont(params.fontPath);
    ImFontAtlas *ownerAtlas = primaryFont != nullptr ? primaryFont->OwnerAtlas : nullptr;
    const float lineFontSize = ResolveFontSize(params.fontSize);
    const float wrapWidth = params.wrapWidth > 0.0f ? params.wrapWidth : 0.0f;
    const float lineHeight = std::max(params.lineHeight, 0.1f);
    const bool explicitFontSize = params.fontSize > 0.0f;
    const uint64_t fontGen = FontCacheGeneration();

    if (primaryFont != nullptr) {
        uint64_t h = 14695981039346656037ull;
        h = HashValue(h, fontGen);
        h = HashValue(h, ctx);
        h = HashValue(h, primaryFont);
        h = HashValue(h, ownerAtlas);
        h = HashValue(h, lineFontSize);
        h = HashValue(h, wrapWidth);
        h = HashValue(h, lineHeight);
        h = HashValue(h, params.letterSpacing);
        const uint8_t flags = static_cast<uint8_t>((explicitFontSize ? 1u : 0u) | (params.richText ? 2u : 0u));
        h = HashValue(h, flags);
        h = HashMix(h, params.text.data(), params.text.size());
        const size_t fallbackCount = params.fallbackFontPaths.size();
        h = HashValue(h, fallbackCount);
        for (const std::string &fb : params.fallbackFontPaths)
            h = HashMix(h, fb.data(), fb.size());
        if (h == 0)
            h = 1;

        auto &set = cache.sets[h & (LayoutResultCache::kSets - 1)];
        for (auto &way : set) {
            if (way.hash == h && way.result && way.fontGeneration == fontGen && way.imguiContext == ctx &&
                way.primaryFont == primaryFont && way.ownerAtlas == ownerAtlas &&
                std::memcmp(&way.lineFontSize, &lineFontSize, sizeof(float)) == 0 &&
                std::memcmp(&way.wrapWidth, &wrapWidth, sizeof(float)) == 0 &&
                std::memcmp(&way.lineHeight, &lineHeight, sizeof(float)) == 0 &&
                std::memcmp(&way.letterSpacing, &params.letterSpacing, sizeof(float)) == 0 &&
                way.explicitFontSize == explicitFontSize && way.richText == params.richText &&
                way.text == params.text && way.fallbackFontPaths == params.fallbackFontPaths) {
                way.lastUsed = ++cache.clock;
                if (way.result->font != nullptr && way.result->font->OwnerAtlas != nullptr) {
                    (void)way.result->font->GetFontBaked(way.result->fontSize);
                    for (size_t i = 0; i < way.result->fallbackFonts.size(); ++i) {
                        if (way.result->fallbackFonts[i] != nullptr &&
                            way.result->fallbackFonts[i]->OwnerAtlas != nullptr) {
                            (void)way.result->fallbackFonts[i]->GetFontBaked(way.result->fallbackFontSizes[i]);
                        }
                    }
                }
                s_pinnedResult = way.result;
                return *s_pinnedResult;
            }
        }

        auto computed = std::make_shared<TextLayoutResult>(ComputeTextLayout(params, primaryFont, lineFontSize));
        if (computed->font != nullptr && computed->GlyphsReady()) {
            size_t victim = 0;
            for (size_t i = 1; i < LayoutResultCache::kWays; ++i) {
                if (!set[i].result || set[i].lastUsed < set[victim].lastUsed)
                    victim = i;
            }
            auto &slot = set[victim];
            slot.hash = h;
            slot.lastUsed = ++cache.clock;
            slot.fontGeneration = fontGen;
            slot.imguiContext = ctx;
            slot.primaryFont = primaryFont;
            slot.ownerAtlas = ownerAtlas;
            slot.lineFontSize = lineFontSize;
            slot.wrapWidth = wrapWidth;
            slot.lineHeight = lineHeight;
            slot.letterSpacing = params.letterSpacing;
            slot.explicitFontSize = explicitFontSize;
            slot.richText = params.richText;
            slot.fallbackFontPaths = params.fallbackFontPaths;
            slot.text = params.text;
            slot.result = computed;
        }
        s_pinnedResult = std::move(computed);
        return *s_pinnedResult;
    }

    s_pinnedResult = std::make_shared<TextLayoutResult>(ComputeTextLayout(params, primaryFont, lineFontSize));
    return *s_pinnedResult;
}

TextLayoutResult LayoutText(const TextLayoutParams &params)
{
    return LayoutTextCached(params);
}

TextLayoutResult LayoutTextIncremental(const TextLayoutParams &params, const TextLayoutResult *previous)
{
    if (previous == nullptr || !previous->GlyphsReady() || params.richText ||
        (!previous->styles.empty() && previous->styles.size() > 1) || previous->text != previous->displayText ||
        previous->lines.size() < 2 || params.text.size() < previous->text.size() ||
        params.text.compare(0, previous->text.size(), previous->text) != 0) {
        return LayoutText(params);
    }

    ImFont *resolvedFont = params.fontOverride != nullptr ? params.fontOverride : ResolveFont(params.fontPath);
    if (resolvedFont == nullptr || resolvedFont != previous->font ||
        params.fallbackFontPaths.size() != previous->fallbackFonts.size()) {
        return LayoutText(params);
    }
    const float lineFontSize = ResolveFontSize(params.fontSize);
    const float rasterScale = ResolveEmRasterScale(resolvedFont);
    const float expectedFontSize = params.fontSize > 0.0f ? lineFontSize * rasterScale : lineFontSize;
    const float expectedLineAdvance = lineFontSize * std::max(params.lineHeight, 0.1f);
    if (std::abs(expectedFontSize - previous->fontSize) > 1e-4f ||
        std::abs(expectedLineAdvance - previous->lineAdvance) > 1e-4f) {
        return LayoutText(params);
    }
    if (params.text.size() == previous->text.size())
        return *previous;

    const size_t frozenLineCount = previous->lines.size() - 1;
    const size_t tailByteOffset = previous->lines[frozenLineCount].startOffset;
    if (tailByteOffset == 0 || tailByteOffset >= previous->text.size())
        return LayoutText(params);
    // Require an ASCII boundary before tailByteOffset so UTF-8 and NFC cannot merge across the seam.
    if (static_cast<unsigned char>(params.text[tailByteOffset - 1]) >= 0x80u ||
        (tailByteOffset < params.text.size() &&
         (static_cast<unsigned char>(params.text[tailByteOffset]) & 0xC0u) == 0x80u)) {
        return LayoutText(params);
    }

    const size_t frozenGlyphCount = GlyphIndexAt(*previous, tailByteOffset);
    size_t frozenCharCount = 0;
    while (frozenCharCount < previous->characters.size() &&
           previous->characters[frozenCharCount].endOffset <= tailByteOffset) {
        ++frozenCharCount;
    }
    if (frozenCharCount < previous->characters.size() &&
        previous->characters[frozenCharCount].startOffset < tailByteOffset) {
        return LayoutText(params);
    }

    TextLayoutParams tailParams = params;
    tailParams.text = params.text.substr(tailByteOffset);
    TextLayoutResult tail = LayoutText(tailParams);
    if (tail.font == nullptr || !tail.GlyphsReady())
        return tail;

    TextLayoutResult merged{};
    merged.text = params.text;
    merged.displayText = params.text;
    merged.styles.push_back({0, params.text.size(), previous->logicalFontSize});
    merged.font = previous->font;
    merged.fallbackFonts = previous->fallbackFonts;
    merged.fallbackFontSizes = previous->fallbackFontSizes;
    merged.logicalFontSize = previous->logicalFontSize;
    merged.fontSize = previous->fontSize;
    merged.lineAdvance = previous->lineAdvance;
    merged.baseLineHeight = previous->baseLineHeight;

    const float tailYOffset = previous->lines[frozenLineCount].y;
    merged.inkMinY = FLT_MAX;
    merged.inkMaxY = -FLT_MAX;
    merged.totalWidth = 0.0f;

    merged.lines.reserve(frozenLineCount + tail.lines.size());
    for (size_t i = 0; i < frozenLineCount; ++i) {
        const auto &ln = previous->lines[i];
        merged.lines.push_back(ln);
        merged.totalWidth = std::max(merged.totalWidth, ln.width);
    }

    merged.glyphs.reserve(frozenGlyphCount + tail.glyphs.size());
    for (size_t i = 0; i < frozenGlyphCount; ++i) {
        const auto &g = previous->glyphs[i];
        merged.glyphs.push_back(g);
        if (g.line < frozenLineCount) {
            if (g.visible) {
                merged.inkMinY = std::min(merged.inkMinY, g.originY + g.inkMinY);
                merged.inkMaxY = std::max(merged.inkMaxY, g.originY + g.inkMaxY);
            } else {
                const auto &ln = merged.lines[g.line];
                merged.inkMinY = std::min(merged.inkMinY, ln.y);
                merged.inkMaxY = std::max(merged.inkMaxY, ln.y + ln.height);
            }
        }
    }

    merged.characters.reserve(frozenCharCount + tail.characters.size());
    for (size_t i = 0; i < frozenCharCount; ++i)
        merged.characters.push_back(previous->characters[i]);

    for (auto ln : tail.lines) {
        ln.startOffset += tailByteOffset;
        ln.endOffset += tailByteOffset;
        ln.glyphStart += frozenGlyphCount;
        ln.glyphEnd += frozenGlyphCount;
        ln.y += tailYOffset;
        merged.totalWidth = std::max(merged.totalWidth, ln.width);
        merged.lines.push_back(ln);
    }

    for (auto g : tail.glyphs) {
        g.startOffset += tailByteOffset;
        g.endOffset += tailByteOffset;
        g.character += frozenCharCount;
        if (g.line != text::NoWord) {
            g.line += frozenLineCount;
            g.originY += tailYOffset;
            g.bounds[1] += tailYOffset;
            g.bounds[3] += tailYOffset;
        }
        merged.glyphs.push_back(g);
    }
    if (!tail.lines.empty()) {
        merged.inkMinY = std::min(merged.inkMinY, tail.inkMinY + tailYOffset);
        merged.inkMaxY = std::max(merged.inkMaxY, tail.inkMaxY + tailYOffset);
    }

    const size_t wordOffset = frozenCharCount > 0 && previous->characters[frozenCharCount - 1].word != text::NoWord
                                  ? previous->characters[frozenCharCount - 1].word + 1
                                  : 0;
    for (auto ch : tail.characters) {
        ch.startOffset += tailByteOffset;
        ch.endOffset += tailByteOffset;
        ch.glyphStart += frozenGlyphCount;
        ch.glyphEnd += frozenGlyphCount;
        ch.line += frozenLineCount;
        if (ch.word != text::NoWord)
            ch.word += wordOffset;
        ch.bounds[1] += tailYOffset;
        ch.bounds[3] += tailYOffset;
        merged.characters.push_back(ch);
    }

    if (!merged.lines.empty())
        merged.totalHeight = merged.lines.back().y + merged.lines.back().height;
    return merged;
}

std::shared_ptr<TextLayoutResult> CreateTextLayout(const TextLayoutParams &params)
{
    if (ImGui::GetCurrentContext() == nullptr)
        throw std::logic_error("Text layout requires an initialized UI renderer");
    auto layout = std::make_shared<TextLayoutResult>(LayoutText(params));
    if (layout->font == nullptr)
        throw std::runtime_error("Text layout font is unavailable");
    return layout;
}

GlyphDrawScope::GlyphDrawScope(ImDrawList &draw, const TextGlyph &glyph, float size)
    : m_draw(draw), m_font(*glyph.font), m_size(size),
      m_codepoint(static_cast<ImWchar>(glyph.codepoint <= IM_UNICODE_CODEPOINT_MAX ? glyph.codepoint
                                                                                   : IM_UNICODE_CODEPOINT_INVALID)),
      m_drawable(false), m_rebind(false)
{
    auto *baked = m_font.GetFontBaked(size);
    const bool exactBake = baked != nullptr && IsExactFontBake(m_font, *baked, size);
    const auto *raster = exactBake ? FindLayoutGlyph(glyph, *baked, m_codepoint) : nullptr;
    if (!raster || !raster->Visible)
        return;
    m_drawable = true;

    // Baking may replace the atlas, including when recording a Game draw list
    // outside an ImGui frame. Bind the texture that owns these UVs.
    const ImTextureRef texture = m_font.OwnerAtlas->TexRef;
    m_rebind = m_draw._CmdHeader.TexRef != texture;
    if (m_rebind)
        m_draw.PushTextureID(texture);
}

GlyphDrawScope::~GlyphDrawScope()
{
    if (m_rebind)
        m_draw.PopTextureID();
}

void GlyphDrawScope::Render(ImVec2 position, ImU32 color, const ImVec4 *clipRect) const
{
    if (m_drawable)
        m_font.RenderChar(&m_draw, m_size, position, color, m_codepoint, clipRect);
}

void RenderLine(ImDrawList *drawList, const TextLayoutResult &layout, const TextLine &line, float x, float y,
                ImU32 color, const ImVec4 *clipRect)
{
    if (drawList == nullptr || layout.font == nullptr)
        return;

    const auto base = ImGui::ColorConvertU32ToFloat4(color);
    const bool colored = layout.styles.size() > 1 ||
                         (!layout.styles.empty() && layout.styles.front().color != std::array<float, 4>{1, 1, 1, 1});
    for (size_t index = line.glyphStart; index < line.glyphEnd; ++index) {
        const TextGlyph &glyph = layout.glyphs[index];
        if (!glyph.font)
            continue;
        const ImU32 tint = colored ? ImGui::ColorConvertFloat4ToU32({base.x * glyph.color[0], base.y * glyph.color[1],
                                                                     base.z * glyph.color[2], base.w * glyph.color[3]})
                                   : color;
        const GlyphDrawScope draw(*drawList, glyph, glyph.fontSize);
        draw.Render({x + glyph.originX, y + glyph.originY - line.y}, tint, clipRect);
    }
}

void RenderTextBox(ImDrawList *drawList, float minX, float minY, float maxX, float maxY, const TextLayoutResult &layout,
                   ImU32 color, float alignX, float alignY, const ImVec4 *clipRect)
{
    if (drawList == nullptr || layout.font == nullptr || layout.lines.empty())
        return;

    const float boxWidth = maxX - minX;
    const float boxHeight = maxY - minY;
    const float inkHeight = layout.inkMaxY - layout.inkMinY;
    const float baseY = minY + (boxHeight - inkHeight) * alignY - layout.inkMinY;

    for (size_t index = 0; index < layout.lines.size(); ++index) {
        const TextLine &line = layout.lines[index];
        const float lineX = minX + (boxWidth - line.width) * alignX;
        const float lineY = baseY + line.y;
        RenderLine(drawList, layout, line, lineX, lineY, color, clipRect);
    }
}

} // namespace infernux::textlayout
