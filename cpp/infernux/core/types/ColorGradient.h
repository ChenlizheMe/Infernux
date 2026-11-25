#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernux
{

/// Interpolation of an authored color Gradient (Python ``infernux.graph.ramp.Gradient``).
enum class ColorGradientMode : uint8_t
{
    Linear = 0,
    Fixed = 1,
    PerceptualBlend = 2,
};

/// Linear RGB(A) color at a normalized time in [0, 1]; HDR channels are allowed.
struct ColorGradientKey
{
    float time = 0.0f;
    glm::vec4 color{1.0f};

    [[nodiscard]] bool operator==(const ColorGradientKey &other) const noexcept
    {
        return time == other.time && color == other.color;
    }
};

namespace color_gradient
{

inline constexpr const char *ModeNames[] = {"linear", "fixed", "perceptual_blend"};
inline constexpr size_t MaxKeys = 16;

inline glm::vec3 LinearRgbToOklab(const glm::vec3 &color)
{
    const float l = std::cbrt(0.4122214708f * color.r + 0.5363325363f * color.g + 0.0514459929f * color.b);
    const float m = std::cbrt(0.2119034982f * color.r + 0.6806995451f * color.g + 0.1073969566f * color.b);
    const float s = std::cbrt(0.0883024619f * color.r + 0.2817188376f * color.g + 0.6299787005f * color.b);
    return {0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
            1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
            0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s};
}

inline glm::vec3 OklabToLinearRgb(const glm::vec3 &color)
{
    const float l = color.x + 0.3963377774f * color.y + 0.2158037573f * color.z;
    const float m = color.x - 0.1055613458f * color.y - 0.0638541728f * color.z;
    const float s = color.x - 0.0894841775f * color.y - 1.2914855480f * color.z;
    return {4.0767416621f * l * l * l - 3.3077115913f * m * m * m + 0.2309699292f * s * s * s,
            -1.2684380046f * l * l * l + 2.6097574011f * m * m * m - 0.3413193965f * s * s * s,
            -0.0041960863f * l * l * l - 0.7034186147f * m * m * m + 1.7076147010f * s * s * s};
}

inline glm::vec4 Evaluate(const std::vector<ColorGradientKey> &keys, float time, ColorGradientMode mode)
{
    if (keys.empty())
        return glm::vec4(1.0f);
    if (keys.size() == 1 || time <= keys.front().time)
        return keys.front().color;
    if (time >= keys.back().time)
        return keys.back().color;
    const auto right = std::upper_bound(keys.begin(), keys.end(), time,
                                        [](float sample, const ColorGradientKey &key) { return sample < key.time; });
    const auto &a = *(right - 1);
    const auto &b = *right;
    if (mode == ColorGradientMode::Fixed)
        return a.color;
    const float t = (time - a.time) / (b.time - a.time);
    if (mode == ColorGradientMode::PerceptualBlend)
        return glm::vec4(OklabToLinearRgb(glm::mix(LinearRgbToOklab(glm::vec3(a.color)),
                                                   LinearRgbToOklab(glm::vec3(b.color)), t)),
                         glm::mix(a.color.a, b.color.a, t));
    return glm::mix(a.color, b.color, t);
}

/// Same document as Python ``Gradient.to_dict``: {"keys": [{"time", "color": [r, g, b, a]}], "mode": "linear"}.
inline nlohmann::json ToJson(const std::vector<ColorGradientKey> &keys, ColorGradientMode mode)
{
    nlohmann::json document = {{"keys", nlohmann::json::array()}, {"mode", ModeNames[static_cast<size_t>(mode)]}};
    for (const auto &key : keys)
        document["keys"].push_back({{"time", key.time}, {"color", {key.color.r, key.color.g, key.color.b, key.color.a}}});
    return document;
}

/// Throws std::invalid_argument for anything Python's Gradient would also reject.
inline void FromJson(const nlohmann::json &document, std::vector<ColorGradientKey> &keys, ColorGradientMode &mode,
                     const char *owner)
{
    const std::string prefix = std::string(owner) + " color gradient";
    if (!document.is_object() || !document.contains("keys") || !document.contains("mode") ||
        !document["keys"].is_array() || !document["mode"].is_string())
        throw std::invalid_argument(prefix + " requires keys and mode");
    const auto &name = document["mode"].get_ref<const std::string &>();
    const auto found = std::find(std::begin(ModeNames), std::end(ModeNames), name);
    if (found == std::end(ModeNames))
        throw std::invalid_argument(prefix + " mode must be linear, fixed or perceptual_blend");
    const auto &entries = document["keys"];
    if (entries.empty() || entries.size() > MaxKeys)
        throw std::invalid_argument(prefix + " requires between 1 and 16 keys");
    std::vector<ColorGradientKey> parsed;
    for (const auto &entry : entries) {
        if (!entry.is_object() || !entry.contains("time") || !entry.contains("color") || !entry["time"].is_number() ||
            !entry["color"].is_array() || entry["color"].size() != 4)
            throw std::invalid_argument(prefix + " keys require time and four color channels");
        ColorGradientKey key{entry["time"].get<float>(), glm::vec4(0.0f)};
        for (int channel = 0; channel < 4; ++channel) {
            if (!entry["color"][channel].is_number())
                throw std::invalid_argument(prefix + " color channels must be numbers");
            key.color[channel] = entry["color"][channel].get<float>();
        }
        if (!std::isfinite(key.time) || key.time < 0.0f || key.time > 1.0f ||
            !std::isfinite(key.color.r + key.color.g + key.color.b + key.color.a))
            throw std::invalid_argument(prefix + " keys must be finite with times in [0, 1]");
        if (!parsed.empty() && parsed.back().time >= key.time)
            throw std::invalid_argument(prefix + " key times must be strictly increasing");
        parsed.push_back(key);
    }
    keys = std::move(parsed);
    mode = static_cast<ColorGradientMode>(found - std::begin(ModeNames));
}

} // namespace color_gradient
} // namespace infernux
