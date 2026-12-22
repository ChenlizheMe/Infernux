#pragma once

#define GLM_FORCE_RADIANS
#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif

#include "Component.h"
#include <algorithm>
#include <cmath>
#include <core/types/ColorGradient.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>

namespace infernux
{

/**
 * @brief Light type enumeration (matches Unity's LightType)
 */
enum class LightType
{
    Directional = 0, ///< Infinite distance light (sun-like)
    Point = 1,       ///< Omni-directional point light
    Spot = 2,        ///< Cone-shaped spotlight
    Area = 3         ///< Rectangle emitter evaluated at runtime
};

/**
 * @brief Shadow type for lights
 */
enum class LightShadows
{
    None = 0, ///< No shadows
    Hard = 1, ///< Hard edge shadows
    Soft = 2  ///< Filtered soft shadows
};

/**
 * @brief Light rendering mode
 */
enum class LightRenderMode
{
    Auto = 0,       ///< Automatic based on importance
    ForcePixel = 1, ///< Always per-pixel lighting
    ForceVertex = 2 ///< Always per-vertex lighting
};

enum class LightColorMode
{
    Color = 0,
    FilterAndTemperature = 1,
};

enum class LightInfluenceDomain : uint32_t
{
    Geometry = 1u << 0u,
    Particles = 1u << 1u,
};

constexpr uint32_t AllLightInfluenceDomains =
    static_cast<uint32_t>(LightInfluenceDomain::Geometry) | static_cast<uint32_t>(LightInfluenceDomain::Particles);

/**
 * @brief Light component - Base class for all light sources.
 *
 * Follows Unity's Light component API for familiarity.
 * Attach to a GameObject to illuminate the scene.
 *
 * Usage:
 *   auto lightObj = scene->CreateGameObject("Directional Light");
 *   auto light = lightObj->AddComponent<Light>();
 *   light->SetLightType(LightType::Directional);
 *   light->SetColor(glm::vec3(1.0f, 0.95f, 0.9f));
 *   light->SetIntensity(1.0f);
 */
class Light : public Component
{
  public:
    static constexpr float ShadowDepthBiasTexels = 1.0f;
    static constexpr float ShadowNormalBiasTexels = 1.0f;

    Light() = default;
    ~Light() override;

    void OnEnable() override;
    void OnDisable() override;

    [[nodiscard]] const char *GetTypeName() const override
    {
        return "Light";
    }

    // ========================================================================
    // Light Type
    // ========================================================================

    [[nodiscard]] LightType GetLightType() const
    {
        return m_lightType;
    }
    void SetLightType(LightType type)
    {
        SetPresentationValue(m_lightType, decltype(m_lightType)(type));
    }

    // ========================================================================
    // Color & Intensity (Unity-style)
    // ========================================================================

    /// @brief Authored sRGB color; a filter when color temperature is enabled.
    [[nodiscard]] glm::vec3 GetColor() const
    {
        return m_color;
    }
    void SetColor(const glm::vec3 &color)
    {
        SetPresentationValue(m_color, decltype(m_color)(color));
        UpdateEffectiveColorCache();
    }
    void SetColor(float r, float g, float b)
    {
        SetPresentationValue(m_color, decltype(m_color)(glm::vec3(r, g, b)));
        UpdateEffectiveColorCache();
    }

    [[nodiscard]] bool GetUseColorTemperature() const
    {
        return m_useColorTemperature;
    }
    void SetUseColorTemperature(bool enabled)
    {
        SetPresentationValue(m_useColorTemperature, decltype(m_useColorTemperature)(enabled));
        UpdateEffectiveColorCache();
    }
    [[nodiscard]] LightColorMode GetColorMode() const
    {
        return m_useColorTemperature ? LightColorMode::FilterAndTemperature : LightColorMode::Color;
    }
    void SetColorMode(LightColorMode mode)
    {
        SetUseColorTemperature(mode == LightColorMode::FilterAndTemperature);
    }

    [[nodiscard]] float GetColorTemperature() const
    {
        return m_colorTemperature;
    }
    void SetColorTemperature(float kelvin)
    {
        if (std::isfinite(kelvin))
            SetPresentationValue(m_colorTemperature,
                                 decltype(m_colorTemperature)(glm::clamp(kelvin, 1000.0f, 20000.0f)));
        UpdateEffectiveColorCache();
    }

    /// @brief Authored color after optional Kelvin tint, in sRGB for editor display.
    [[nodiscard]] glm::vec3 GetEffectiveColor() const;

    /// @brief Effective emitted color converted to linear RGB for shader input.
    [[nodiscard]] glm::vec3 GetLinearColor() const;

    /// @brief Get light intensity (multiplier for color)
    [[nodiscard]] float GetIntensity() const
    {
        return m_intensity;
    }
    void SetIntensity(float intensity)
    {
        SetPresentationValue(m_intensity, decltype(m_intensity)(std::max(intensity, 0.0f)));
    }

    /// @brief Get final emitted color in linear RGB, including intensity.
    [[nodiscard]] glm::vec3 GetFinalColor() const
    {
        return GetLinearColor() * m_intensity;
    }

    // ========================================================================
    // Range & Attenuation (Point/Spot lights)
    // ========================================================================

    /// @brief Get light range (for Point/Spot lights)
    [[nodiscard]] float GetRange() const
    {
        return m_range;
    }
    void SetRange(float range)
    {
        SetPresentationValue(m_range, decltype(m_range)(std::max(range, 0.001f)));
    }

    // ========================================================================
    // Spot Light Settings
    // ========================================================================

    /// @brief Get spot angle in degrees (inner cone)
    [[nodiscard]] float GetSpotAngle() const
    {
        return m_spotAngle;
    }
    void SetSpotAngle(float angle)
    {
        SetPresentationValue(m_spotAngle,
                             decltype(m_spotAngle)(glm::clamp(angle, 0.1f, std::max(m_outerSpotAngle, 0.1f))));
    }

    /// @brief Get outer spot angle in degrees
    [[nodiscard]] float GetOuterSpotAngle() const
    {
        return m_outerSpotAngle;
    }
    void SetOuterSpotAngle(float angle)
    {
        SetPresentationValue(m_outerSpotAngle,
                             decltype(m_outerSpotAngle)(glm::clamp(angle, std::max(m_spotAngle, 0.1f), 179.0f)));
    }

    [[nodiscard]] glm::vec2 GetAreaSize() const
    {
        return m_areaSize;
    }
    void SetAreaSize(const glm::vec2 &size)
    {
        SetPresentationValue(m_areaSize, decltype(m_areaSize)(glm::max(size, glm::vec2(0.001f))));
    }
    [[nodiscard]] bool GetAreaTwoSided() const
    {
        return m_areaTwoSided;
    }
    void SetAreaTwoSided(bool twoSided)
    {
        SetPresentationValue(m_areaTwoSided, decltype(m_areaTwoSided)(twoSided));
    }

    // ========================================================================
    // Shadows
    // ========================================================================

    [[nodiscard]] LightShadows GetShadows() const
    {
        return m_shadows;
    }
    void SetShadows(LightShadows shadows)
    {
        SetPresentationValue(m_shadows, decltype(m_shadows)(shadows));
    }

    [[nodiscard]] float GetShadowStrength() const
    {
        return m_shadowStrength;
    }
    void SetShadowStrength(float strength)
    {
        SetPresentationValue(m_shadowStrength, decltype(m_shadowStrength)(glm::clamp(strength, 0.0f, 1.0f)));
    }

    [[nodiscard]] float GetShadowBias() const
    {
        return ShadowDepthBiasTexels;
    }

    [[nodiscard]] float GetShadowNormalBias() const
    {
        return ShadowNormalBiasTexels;
    }

    [[nodiscard]] float GetShadowSoftness() const
    {
        return m_shadowSoftness;
    }
    void SetShadowSoftness(float softness)
    {
        SetPresentationValue(m_shadowSoftness, decltype(m_shadowSoftness)(glm::clamp(softness, 0.25f, 8.0f)));
    }

    /// @brief The scene's single Sun: directional light 0, screen-space shadows and the sky disc.
    [[nodiscard]] bool IsSun() const
    {
        return m_sun;
    }
    /// Marking a Sun clears the flag on every other Light in the same scene.
    void SetSun(bool sun);

    /// The Sun's color over a 24 h day (linear RGB, HDR); it replaces the authored color while
    /// this light is the Sun. The default follows Tiny Glade's day, 1 at noon's brightest channel.
    [[nodiscard]] const std::vector<ColorGradientKey> &GetSunColorGradient() const
    {
        return m_sunColorGradient;
    }
    [[nodiscard]] ColorGradientMode GetSunColorGradientMode() const
    {
        return m_sunColorGradientMode;
    }
    [[nodiscard]] nlohmann::json GetSunColorGradientDocument() const;
    void SetSunColorGradientDocument(const nlohmann::json &document);
    [[nodiscard]] static const std::vector<ColorGradientKey> &DefaultSunColorGradient();

    /// Hour on a 24 h clock picking the Sun's color and the sky's; the direction stays the transform's.
    [[nodiscard]] float GetTimeOfDay() const
    {
        return m_timeOfDay;
    }
    void SetTimeOfDay(float hours);

    // ========================================================================
    // Rendering
    // ========================================================================

    [[nodiscard]] LightRenderMode GetRenderMode() const
    {
        return m_renderMode;
    }
    void SetRenderMode(LightRenderMode mode)
    {
        SetPresentationValue(m_renderMode, decltype(m_renderMode)(mode));
    }

    /// @brief Get culling mask (which layers this light affects)
    [[nodiscard]] uint32_t GetCullingMask() const
    {
        return m_cullingMask;
    }
    void SetCullingMask(uint32_t mask)
    {
        SetPresentationValue(m_cullingMask, decltype(m_cullingMask)(mask));
    }

    [[nodiscard]] uint32_t GetInfluenceDomains() const
    {
        return m_influenceDomains;
    }
    [[nodiscard]] bool GetAffectGeometry() const
    {
        return (m_influenceDomains & static_cast<uint32_t>(LightInfluenceDomain::Geometry)) != 0u;
    }
    void SetAffectGeometry(bool enabled)
    {
        SetInfluenceDomain(LightInfluenceDomain::Geometry, enabled);
    }
    [[nodiscard]] bool GetAffectParticles() const
    {
        return (m_influenceDomains & static_cast<uint32_t>(LightInfluenceDomain::Particles)) != 0u;
    }
    void SetAffectParticles(bool enabled)
    {
        SetInfluenceDomain(LightInfluenceDomain::Particles, enabled);
    }

    // ========================================================================
    // Baking
    // ========================================================================

    /// @brief Check if this light contributes to baked lightmaps
    [[nodiscard]] bool IsBaked() const
    {
        return m_baked;
    }
    void SetBaked(bool baked)
    {
        SetPresentationValue(m_baked, decltype(m_baked)(baked));
    }

    // ========================================================================
    // Serialization
    // ========================================================================

    [[nodiscard]] nlohmann::json SerializeDocument() const override;
    static void ValidateSerializedDocument(const nlohmann::json &document);
    bool DeserializeDocument(const nlohmann::json &document) override;
    [[nodiscard]] std::unique_ptr<Component> Clone() const override;

  protected:
    // Light properties
    LightType m_lightType = LightType::Directional;
    glm::vec3 m_color = glm::vec3(1.0f, 1.0f, 1.0f);
    bool m_useColorTemperature = false;
    float m_colorTemperature = 6500.0f;
    glm::vec3 m_effectiveLinearColor = glm::vec3(1.0f);
    float m_intensity = 1.0f;

    // Range (Point/Spot)
    float m_range = 10.0f;

    // Spot light
    float m_spotAngle = 30.0f;      // Inner cone angle
    float m_outerSpotAngle = 45.0f; // Outer cone angle
    glm::vec2 m_areaSize{1.6f, 1.0f};
    bool m_areaTwoSided = false;

    // Shadows
    LightShadows m_shadows = LightShadows::Hard;
    float m_shadowStrength = 1.0f;
    float m_shadowSoftness = 1.5f;
    bool m_sun = false;
    std::vector<ColorGradientKey> m_sunColorGradient = DefaultSunColorGradient();
    ColorGradientMode m_sunColorGradientMode = ColorGradientMode::Linear;
    float m_timeOfDay = 12.0f;

    // Rendering
    LightRenderMode m_renderMode = LightRenderMode::Auto;
    uint32_t m_cullingMask = 0xFFFFFFFF; // All layers by default
    uint32_t m_influenceDomains = AllLightInfluenceDomains;

    // Baking
    bool m_baked = false;

  private:
    void UpdateEffectiveColorCache();

    void SetInfluenceDomain(LightInfluenceDomain domain, bool enabled)
    {
        const uint32_t bit = static_cast<uint32_t>(domain);
        SetPresentationValue(m_influenceDomains, decltype(m_influenceDomains)(enabled ? (m_influenceDomains | bit)
                                                                                      : (m_influenceDomains & ~bit)));
    }
};

} // namespace infernux
