#pragma once

#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include <iterator>

namespace infernux
{

/// Sky color preset of a sky material: Tiny Glade's four glades, or the material's own colors.
enum class SkySeason : int
{
    Flowery = 0, ///< spring and summer
    Autumn = 1,
    Winter = 2,
    Olden = 3,
    Custom = 4, ///< authored horizon/zenith colors, following the Flowery day
};
inline constexpr int SkySeasonCount = 5;

inline float SunSkyLuminance(const glm::vec3 &color) noexcept
{
    return glm::dot(color, glm::vec3(0.2126f, 0.7152f, 0.0722f));
}

/// An authored sky color under a sky key: scaled by the key's brightness during the day, then
/// turned to the key's hue at the authored color's luminance.
inline glm::vec3 ApplySunSky(const glm::vec3 &color, const glm::vec4 &key) noexcept
{
    const glm::vec3 hue(key);
    return glm::mix(color * SunSkyLuminance(hue), hue * SunSkyLuminance(color), key.w);
}

namespace sun_sky
{

/// Tiny Glade sun_sky keys (linear sky_low, sky_high) on a 24 h clock. Its time_of_day has noon at
/// 0.17, sunset at 0.50 and sunrise at 0.84; day maps onto 06:00-18:00 and night onto 18:00-06:00.
struct Key
{
    float hour;
    glm::vec3 low, high;
};

inline constexpr Key Flowery[] = {
    {3.529f, {0.015f, 0.032f, 0.079f}, {0.038f, 0.079f, 0.396f}},
    {4.941f, {0.065f, 0.027f, 0.180f}, {0.059f, 0.113f, 0.529f}},
    {5.647f, {0.070f, 0.011f, 0.105f}, {0.050f, 0.100f, 0.488f}},
    {6.273f, {0.223f, 0.039f, 0.037f}, {0.060f, 0.039f, 0.180f}},
    {7.200f, {0.096f, 0.025f, 0.017f}, {0.040f, 0.035f, 0.131f}},
    {8.000f, {0.175f, 0.194f, 0.131f}, {0.059f, 0.126f, 0.308f}},
    {8.909f, {0.174f, 0.271f, 0.324f}, {0.107f, 0.127f, 0.275f}},
    {9.691f, {0.223f, 0.292f, 0.358f}, {0.090f, 0.228f, 0.306f}},
    {11.455f, {0.223f, 0.292f, 0.358f}, {0.090f, 0.228f, 0.306f}},
    {13.818f, {0.223f, 0.292f, 0.358f}, {0.090f, 0.228f, 0.306f}},
    {14.545f, {0.187f, 0.174f, 0.251f}, {0.093f, 0.154f, 0.230f}},
    {15.745f, {0.303f, 0.116f, 0.032f}, {0.060f, 0.073f, 0.201f}},
    {16.582f, {0.235f, 0.101f, 0.022f}, {0.074f, 0.057f, 0.167f}},
    {17.691f, {0.147f, 0.058f, 0.027f}, {0.031f, 0.018f, 0.107f}},
    {18.459f, {0.035f, 0.018f, 0.189f}, {0.046f, 0.067f, 0.750f}},
    {19.588f, {0.011f, 0.029f, 0.123f}, {0.012f, 0.022f, 0.270f}},
};

inline constexpr Key Autumn[] = {
    {3.529f, {0.015f, 0.032f, 0.079f}, {0.038f, 0.079f, 0.396f}},
    {4.941f, {0.065f, 0.027f, 0.180f}, {0.059f, 0.113f, 0.529f}},
    {5.647f, {0.070f, 0.011f, 0.105f}, {0.050f, 0.100f, 0.488f}},
    {6.273f, {0.223f, 0.039f, 0.037f}, {0.060f, 0.039f, 0.180f}},
    {7.200f, {0.096f, 0.025f, 0.017f}, {0.040f, 0.035f, 0.131f}},
    {8.000f, {0.178f, 0.131f, 0.194f}, {0.113f, 0.153f, 0.327f}},
    {8.909f, {0.214f, 0.232f, 0.345f}, {0.107f, 0.127f, 0.275f}},
    {9.691f, {0.329f, 0.311f, 0.405f}, {0.071f, 0.108f, 0.157f}},
    {11.636f, {0.269f, 0.240f, 0.391f}, {0.046f, 0.095f, 0.160f}},
    {13.818f, {0.319f, 0.288f, 0.451f}, {0.046f, 0.095f, 0.160f}},
    {14.545f, {0.274f, 0.125f, 0.168f}, {0.070f, 0.101f, 0.163f}},
    {15.745f, {0.303f, 0.116f, 0.032f}, {0.060f, 0.073f, 0.201f}},
    {16.582f, {0.235f, 0.028f, 0.022f}, {0.074f, 0.057f, 0.167f}},
    {17.691f, {0.147f, 0.027f, 0.031f}, {0.031f, 0.018f, 0.107f}},
    {18.459f, {0.035f, 0.018f, 0.189f}, {0.046f, 0.067f, 0.750f}},
    {19.588f, {0.011f, 0.029f, 0.123f}, {0.012f, 0.022f, 0.270f}},
};

inline constexpr Key Winter[] = {
    {3.529f, {0.015f, 0.032f, 0.079f}, {0.022f, 0.048f, 0.247f}},
    {4.941f, {0.065f, 0.027f, 0.180f}, {0.032f, 0.057f, 0.256f}},
    {5.647f, {0.070f, 0.011f, 0.105f}, {0.025f, 0.042f, 0.173f}},
    {6.273f, {0.223f, 0.039f, 0.037f}, {0.060f, 0.039f, 0.180f}},
    {7.200f, {0.096f, 0.025f, 0.017f}, {0.040f, 0.035f, 0.131f}},
    {8.000f, {0.175f, 0.194f, 0.131f}, {0.059f, 0.105f, 0.308f}},
    {8.909f, {0.174f, 0.271f, 0.324f}, {0.107f, 0.127f, 0.275f}},
    {9.691f, {0.265f, 0.415f, 0.573f}, {0.042f, 0.097f, 0.204f}},
    {13.818f, {0.206f, 0.312f, 0.425f}, {0.046f, 0.113f, 0.241f}},
    {14.545f, {0.237f, 0.210f, 0.143f}, {0.119f, 0.175f, 0.283f}},
    {15.745f, {0.303f, 0.116f, 0.032f}, {0.060f, 0.073f, 0.201f}},
    {16.582f, {0.235f, 0.028f, 0.022f}, {0.074f, 0.057f, 0.167f}},
    {17.691f, {0.147f, 0.027f, 0.031f}, {0.031f, 0.018f, 0.107f}},
    {18.459f, {0.035f, 0.018f, 0.189f}, {0.021f, 0.025f, 0.161f}},
    {19.588f, {0.011f, 0.029f, 0.123f}, {0.037f, 0.046f, 0.255f}},
};

inline constexpr Key Olden[] = {
    {3.529f, {0.013f, 0.030f, 0.103f}, {0.008f, 0.051f, 0.080f}},
    {4.941f, {0.065f, 0.027f, 0.180f}, {0.020f, 0.087f, 0.151f}},
    {5.647f, {0.070f, 0.011f, 0.105f}, {0.025f, 0.091f, 0.173f}},
    {6.273f, {0.223f, 0.039f, 0.037f}, {0.060f, 0.039f, 0.180f}},
    {7.200f, {0.039f, 0.067f, 0.145f}, {0.134f, 0.106f, 0.271f}},
    {8.000f, {0.035f, 0.085f, 0.136f}, {0.171f, 0.156f, 0.377f}},
    {8.909f, {0.146f, 0.146f, 0.146f}, {0.177f, 0.242f, 0.358f}},
    {9.691f, {0.146f, 0.169f, 0.193f}, {0.151f, 0.239f, 0.396f}},
    {11.636f, {0.146f, 0.169f, 0.193f}, {0.099f, 0.206f, 0.396f}},
    {13.382f, {0.146f, 0.169f, 0.193f}, {0.099f, 0.206f, 0.396f}},
    {14.545f, {0.146f, 0.169f, 0.193f}, {0.099f, 0.206f, 0.396f}},
    {16.091f, {0.145f, 0.167f, 0.191f}, {0.097f, 0.200f, 0.385f}},
    {16.418f, {0.141f, 0.080f, 0.080f}, {0.030f, 0.053f, 0.085f}},
    {17.000f, {0.065f, 0.033f, 0.038f}, {0.039f, 0.032f, 0.113f}},
    {17.691f, {0.146f, 0.033f, 0.033f}, {0.047f, 0.045f, 0.216f}},
    {18.459f, {0.035f, 0.018f, 0.189f}, {0.021f, 0.111f, 0.161f}},
    {19.588f, {0.011f, 0.029f, 0.123f}, {0.008f, 0.051f, 0.080f}},
    {23.118f, {0.013f, 0.030f, 0.103f}, {0.008f, 0.051f, 0.080f}},
};

struct KeyRange
{
    const Key *first;
    const Key *last;
};

inline KeyRange Keys(SkySeason season) noexcept
{
    switch (season) {
    case SkySeason::Autumn:
        return {std::begin(Autumn), std::end(Autumn)};
    case SkySeason::Winter:
        return {std::begin(Winter), std::end(Winter)};
    case SkySeason::Olden:
        return {std::begin(Olden), std::end(Olden)};
    default:
        return {std::begin(Flowery), std::end(Flowery)};
    }
}

/// Linear interpolation around the 24 h clock.
inline Key Evaluate(SkySeason season, float hour) noexcept
{
    const KeyRange keys = Keys(season);
    hour = hour - 24.0f * std::floor(hour / 24.0f);
    const Key *right = std::upper_bound(keys.first, keys.last, hour,
                                        [](float value, const Key &key) { return value < key.hour; });
    const Key &b = right == keys.last ? *keys.first : *right;
    const Key &a = right == keys.first ? *(keys.last - 1) : *(right - 1);
    const float start = a.hour > hour ? a.hour - 24.0f : a.hour;
    const float end = b.hour < start ? b.hour + 24.0f : b.hour;
    const float t = end > start ? std::clamp((hour - start) / (end - start), 0.0f, 1.0f) : 0.0f;
    return {hour, glm::mix(a.low, b.low, t), glm::mix(a.high, b.high, t)};
}

} // namespace sun_sky

/// Sky light shared by the sky shaders and ambient lighting, matching InxLightingData's sky block.
struct SkyLight
{
    glm::vec4 horizon{0.0f}; ///< rgb horizon radiance, w = time of day in hours
    glm::vec4 zenith{0.0f};  ///< rgb zenith radiance, w = sky dome night factor
    glm::vec4 ground{0.0f};  ///< rgb ground radiance, w = SkySeason
    glm::vec4 tint{1.0f};    ///< ApplySunSky key turning authored day colors to this time (horizon)
    glm::vec4 zenithTint{1.0f};

    [[nodiscard]] bool operator==(const SkyLight &other) const noexcept
    {
        return horizon == other.horizon && zenith == other.zenith && ground == other.ground && tint == other.tint &&
               zenithTint == other.zenithTint;
    }
};

/// Tiny Glade dims its sky dome by 75% at night: dusk 17:41-18:11, dawn 06:00-07:16.
inline float SkyNightFactor(float hour) noexcept
{
    hour = hour - 24.0f * std::floor(hour / 24.0f);
    const float night =
        hour >= 12.0f ? glm::smoothstep(17.691f, 18.176f, hour) : 1.0f - glm::smoothstep(6.0f, 7.273f, hour);
    return 1.0f - 0.75f * night;
}

/// Sky light at a time of day. Presets use Tiny Glade's colors (its horizon band is sky_low * 1.5);
/// Custom keeps the authored linear horizon/zenith at noon and follows the Flowery day around them.
/// The ground keeps its color and follows the horizon's brightness.
inline SkyLight EvaluateSkyLight(SkySeason season, float hour, const glm::vec3 &customHorizon,
                                 const glm::vec3 &customZenith, const glm::vec3 &ground) noexcept
{
    const auto now = sun_sky::Evaluate(season, hour);
    const auto noon = sun_sky::Evaluate(season, 12.0f);
    const float fromNoon = std::abs(now.hour - 12.0f);
    // Authored day colors take the key's hue by the golden-hour key, 3h45 from noon.
    const float turn = glm::smoothstep(0.0f, 3.745f, fromNoon);
    SkyLight light;
    light.tint = glm::vec4(now.low / SunSkyLuminance(noon.low), turn);
    light.zenithTint = glm::vec4(now.high / SunSkyLuminance(noon.high), turn);
    const bool custom = season == SkySeason::Custom;
    light.horizon = glm::vec4(custom ? ApplySunSky(customHorizon, light.tint) : now.low * 1.5f, now.hour);
    light.zenith = glm::vec4(custom ? ApplySunSky(customZenith, light.zenithTint) : now.high, SkyNightFactor(hour));
    light.ground = glm::vec4(ground * SunSkyLuminance(glm::vec3(light.tint)), static_cast<float>(season));
    return light;
}

} // namespace infernux
