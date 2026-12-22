#pragma once

#include <cstdint>
#include <platform/filesystem/AssetDocument.h>
#include <string>
#include <string_view>

namespace infernux::scene_document_artifact
{
inline constexpr std::string_view Magic = "INXSCENE1";
inline constexpr size_t HeaderSize = Magic.size() + sizeof(uint64_t);

inline std::string RelativePath(const std::string &guid)
{
    return "Library/Artifacts/Scene/" + guid + ".inxscene";
}

inline bool HasHeader(std::string_view bytes)
{
    return bytes.size() >= HeaderSize && bytes.substr(0, Magic.size()) == Magic;
}

inline bool Matches(std::string_view bytes, uint64_t sourceFingerprint)
{
    if (!HasHeader(bytes))
        return false;
    for (size_t i = 0; i < sizeof(sourceFingerprint); ++i)
        if (static_cast<uint8_t>(bytes[Magic.size() + i]) != static_cast<uint8_t>(sourceFingerprint >> (8 * i)))
            return false;
    return true;
}

inline std::string Encode(const nlohmann::json &authoredProjection, uint64_t sourceFingerprint)
{
    auto bytes = EncodeAssetDocument(authoredProjection);
    bytes.insert(0, HeaderSize, '\0');
    bytes.replace(0, Magic.size(), Magic);
    for (size_t i = 0; i < sizeof(sourceFingerprint); ++i)
        bytes[Magic.size() + i] = static_cast<char>(sourceFingerprint >> (8 * i));
    return bytes;
}
} // namespace infernux::scene_document_artifact
