#pragma once

#include "InxPack.h"
#include <zstd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace infernux::inxpack::blocks
{
// Consecutive independent frames followed by little-endian u64 offsets relative
// to the entry. The first is 0 and the sentinel is the start of the table.
// An extent the size of its decoded block stores the original bytes verbatim.
// A bounded index prevents a forged TOC from requesting an unbounded allocation.
constexpr size_t Bytes = 256 * 1024;
constexpr uint64_t MaxEntry = 0xffffffffull;

inline bool Indexed(Codec codec)
{
    return codec == Codec::ZstdDelta4 || codec == Codec::ZstdStereo16;
}

inline size_t IndexSize(uint64_t raw)
{
    return static_cast<size_t>((raw + Bytes - 1) / Bytes + 1) * sizeof(uint64_t);
}

inline size_t RawSize(const Entry &entry, size_t block)
{
    return static_cast<size_t>(std::min<uint64_t>(Bytes, entry.rawBytes - uint64_t(block) * Bytes));
}

inline void ValidateIndex(const Entry &entry, const std::vector<uint64_t> &offsets)
{
    if (offsets.front() != 0 || offsets.back() != entry.storedBytes - IndexSize(entry.rawBytes))
        throw std::runtime_error("InxPack invalid block table: " + entry.path);
    for (size_t i = 0; i + 1 < offsets.size(); ++i) {
        if (offsets[i] >= offsets[i + 1] || offsets[i + 1] - offsets[i] > RawSize(entry, i))
            throw std::runtime_error("InxPack invalid block extent: " + entry.path);
    }
}

// Reset prediction at every block so a seek never needs preceding pixels or
// samples. Unsigned modular arithmetic preserves headers, padding and tails.
inline void Filter(Codec codec, const uint8_t *src, uint8_t *dst, size_t size)
{
    if (codec == Codec::ZstdDelta4) {
        std::memcpy(dst, src, std::min<size_t>(4, size));
        for (size_t i = 4; i < size; ++i)
            dst[i] = static_cast<uint8_t>(src[i] - src[i - 4]);
        return;
    }
    // Second differences per interleaved channel, separated into byte planes.
    uint16_t sample[2]{}, slope[2]{};
    for (size_t i = 0; i < size / 2; ++i) {
        const auto lane = i & 1;
        const uint16_t next = src[2 * i] | (src[2 * i + 1] << 8);
        const uint16_t delta = static_cast<uint16_t>(next - sample[lane]);
        const uint16_t residual = static_cast<uint16_t>(delta - slope[lane]);
        sample[lane] = next;
        slope[lane] = delta;
        dst[i] = static_cast<uint8_t>(residual);
        dst[size / 2 + i] = static_cast<uint8_t>(residual >> 8);
    }
    if (size & 1)
        dst[size - 1] = src[size - 1];
}

inline void Decode(const Entry &entry, const uint8_t *src, size_t stored, size_t size, std::vector<uint8_t> &decoded,
                   std::vector<uint8_t> &scratch)
{
    decoded.resize(size);
    if (stored == size) {
        std::memcpy(decoded.data(), src, size);
        return;
    }
    const bool pixels = entry.codec == Codec::ZstdDelta4;
    auto &filtered = pixels ? decoded : scratch;
    filtered.resize(size);
    if (ZSTD_getFrameContentSize(src, stored) != size || ZSTD_decompress(filtered.data(), size, src, stored) != size)
        throw std::runtime_error("InxPack invalid compressed block: " + entry.path);
    if (pixels) {
        for (size_t i = 4; i < size; ++i)
            decoded[i] = static_cast<uint8_t>(decoded[i] + decoded[i - 4]);
        return;
    }
    uint16_t sample[2]{}, slope[2]{};
    for (size_t i = 0; i < size / 2; ++i) {
        const auto lane = i & 1;
        const uint16_t residual = filtered[i] | (filtered[size / 2 + i] << 8);
        slope[lane] = static_cast<uint16_t>(slope[lane] + residual);
        sample[lane] = static_cast<uint16_t>(sample[lane] + slope[lane]);
        decoded[2 * i] = static_cast<uint8_t>(sample[lane]);
        decoded[2 * i + 1] = static_cast<uint8_t>(sample[lane] >> 8);
    }
    if (size & 1)
        decoded.back() = filtered.back();
}

struct Encoder
{
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> raw, filtered, encoded;
    size_t flushed = 0;

    static size_t Reservation(uint64_t size)
    {
        return 2 * Bytes + ZSTD_compressBound(Bytes) + IndexSize(size);
    }

    void Begin(uint64_t size)
    {
        offsets.clear();
        offsets.reserve(IndexSize(size) / sizeof(uint64_t));
        offsets.push_back(0);
        raw.clear();
        raw.reserve(Bytes);
        filtered.reserve(Bytes);
        encoded.clear();
        encoded.reserve(ZSTD_compressBound(Bytes));
        flushed = 0;
    }

    void Encode(Codec codec, ZSTD_CCtx *context, int level)
    {
        filtered.resize(raw.size());
        Filter(codec, raw.data(), filtered.data(), raw.size());
        encoded.resize(ZSTD_compressBound(raw.size()));
        const auto result =
            ZSTD_compressCCtx(context, encoded.data(), encoded.size(), filtered.data(), raw.size(), level);
        if (ZSTD_isError(result))
            throw std::runtime_error(std::string("InxPack block compression failed: ") + ZSTD_getErrorName(result));
        if (result < raw.size())
            encoded.resize(result);
        else
            encoded.assign(raw.begin(), raw.end());
        offsets.push_back(offsets.back() + encoded.size());
        raw.clear();
        flushed = 0;
    }

    size_t Retained() const
    {
        return offsets.capacity() * sizeof(uint64_t) + raw.capacity() + filtered.capacity() + encoded.capacity();
    }
};
} // namespace infernux::inxpack::blocks
