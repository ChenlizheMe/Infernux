#pragma once

#include <charconv>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernux
{

/// 128-bit asset GUID stored as two 64-bit words.
struct AssetGuid128
{
    uint64_t hi = 0;
    uint64_t lo = 0;

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return hi != 0 || lo != 0;
    }

    constexpr bool operator==(const AssetGuid128 &o) const noexcept
    {
        return hi == o.hi && lo == o.lo;
    }
    constexpr bool operator!=(const AssetGuid128 &o) const noexcept
    {
        return !(*this == o);
    }

    [[nodiscard]] static AssetGuid128 FromHex(std::string_view text)
    {
        // Strip optional hyphens and whitespace
        char compact[32];
        size_t pos = 0;
        for (char ch : text) {
            if (ch == '-' || ch == ' ' || ch == '\t' || ch == '{' || ch == '}')
                continue;
            if (pos >= 32)
                throw std::invalid_argument("AssetGuid128: hex string exceeds 32 hex digits");
            if (ch >= 'A' && ch <= 'F')
                ch = static_cast<char>(ch - 'A' + 'a');
            const bool isHex = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
            if (!isHex)
                throw std::invalid_argument("AssetGuid128: invalid hex character");
            compact[pos++] = ch;
        }
        if (pos == 0)
            return {};
        if (pos != 32)
            throw std::invalid_argument("AssetGuid128: hex string must contain exactly 32 hex digits");

        uint64_t parsedHi = 0;
        uint64_t parsedLo = 0;
        const auto r1 = std::from_chars(compact, compact + 16, parsedHi, 16);
        const auto r2 = std::from_chars(compact + 16, compact + 32, parsedLo, 16);
        if (r1.ec != std::errc{} || r2.ec != std::errc{})
            throw std::invalid_argument("AssetGuid128: failed to parse hex digits");
        return AssetGuid128{parsedHi, parsedLo};
    }

    [[nodiscard]] std::string ToHex() const
    {
        if (!IsValid())
            return {};
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(32, '0');
        for (int i = 0; i < 16; ++i) {
            out[15 - i] = kHex[(hi >> (i * 4)) & 0xFu];
            out[31 - i] = kHex[(lo >> (i * 4)) & 0xFu];
        }
        return out;
    }
};

/// Generational 32-bit runtime asset slot handle: [generation:8 | index:24].
struct AssetHandle32
{
    uint32_t raw = 0;

    static constexpr uint32_t kIndexBits = 24u;
    static constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1u;

    [[nodiscard]] static constexpr AssetHandle32 Pack(uint32_t index, uint8_t generation) noexcept
    {
        if (generation == 0)
            return AssetHandle32{0u};
        return AssetHandle32{(static_cast<uint32_t>(generation) << kIndexBits) | (index & kIndexMask)};
    }

    [[nodiscard]] constexpr uint32_t Index() const noexcept
    {
        return raw & kIndexMask;
    }

    [[nodiscard]] constexpr uint8_t Generation() const noexcept
    {
        return static_cast<uint8_t>(raw >> kIndexBits);
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return Generation() != 0;
    }

    constexpr bool operator==(const AssetHandle32 &o) const noexcept
    {
        return raw == o.raw;
    }
    constexpr bool operator!=(const AssetHandle32 &o) const noexcept
    {
        return raw != o.raw;
    }
};

/// Generational 64-bit multi-world entity/component handle: [worldId:16 | generation:16 | slot:32].
struct EntityHandle64
{
    uint64_t raw = 0;

    [[nodiscard]] static constexpr EntityHandle64 Pack(uint16_t worldId, uint32_t slot, uint16_t generation) noexcept
    {
        if (generation == 0)
            return EntityHandle64{0ull};
        return EntityHandle64{(static_cast<uint64_t>(worldId) << 48u) |
                              (static_cast<uint64_t>(generation) << 32u) |
                              static_cast<uint64_t>(slot)};
    }

    [[nodiscard]] constexpr uint16_t WorldId() const noexcept
    {
        return static_cast<uint16_t>(raw >> 48u);
    }

    [[nodiscard]] constexpr uint16_t Generation() const noexcept
    {
        return static_cast<uint16_t>((raw >> 32u) & 0xFFFFull);
    }

    [[nodiscard]] constexpr uint32_t Slot() const noexcept
    {
        return static_cast<uint32_t>(raw & 0xFFFFFFFFull);
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return Generation() != 0;
    }

    constexpr bool operator==(const EntityHandle64 &o) const noexcept
    {
        return raw == o.raw;
    }
    constexpr bool operator!=(const EntityHandle64 &o) const noexcept
    {
        return raw != o.raw;
    }
};

} // namespace infernux

namespace std
{
template <> struct hash<infernux::AssetGuid128>
{
    size_t operator()(const infernux::AssetGuid128 &g) const noexcept
    {
        return static_cast<size_t>(g.hi ^ (g.lo * 0x9E3779B97F4A7C15ull));
    }
};

template <> struct hash<infernux::AssetHandle32>
{
    size_t operator()(const infernux::AssetHandle32 &h) const noexcept
    {
        return std::hash<uint32_t>{}(h.raw);
    }
};

template <> struct hash<infernux::EntityHandle64>
{
    size_t operator()(const infernux::EntityHandle64 &h) const noexcept
    {
        return std::hash<uint64_t>{}(h.raw);
    }
};
} // namespace std
