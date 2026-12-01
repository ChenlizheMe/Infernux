#pragma once

#include <function/renderer/rhi/RhiDescriptors.h>
#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>

namespace infernux
{

struct UIQuadVertex
{
    std::array<float, 2> position;
    std::array<float, 2> uv;
    float color[4];
};

struct UIWorldVertex
{
    std::array<float, 3> position;
    std::array<float, 2> uv;
    float color[4];
    std::array<float, 2> localPosition;
    float anchor[3];
    std::array<float, 3> localOffset;
    float policy;
};

// Slang reads these bytes through Vulkan push constants or a WebGPU uniform range.
struct alignas(16) ScreenUIPushConstants
{
    std::array<float, 2> scale{};
    std::array<float, 2> translate{};
    float encodeSample = 0.0f;
    std::array<float, 3> materialPadding{};
    std::array<float, 4> materialColor{1.0f, 1.0f, 1.0f, 1.0f};
    float alphaClipThreshold = 0.0f;
    float alphaClipEnabled = 0.0f;
    std::array<float, 2> tailPadding{};
};

struct alignas(16) WorldUIPushConstants
{
    glm::mat4 viewProjection{1.0f};
    glm::vec4 materialColor{1.0f};
    float alphaClipThreshold = 0.0f;
    float alphaClipEnabled = 0.0f;
    std::array<float, 2> screenScale{};
    glm::vec4 cameraRight{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec4 cameraUp{0.0f, 1.0f, 0.0f, 0.0f};
};

static_assert(offsetof(ScreenUIPushConstants, materialColor) == 32);
static_assert(sizeof(ScreenUIPushConstants) == 64);
static_assert(sizeof(WorldUIPushConstants) == 128);

inline ScreenUIPushConstants MakeOrthoPushConstants(uint32_t width, uint32_t height)
{
    ScreenUIPushConstants constants;
    constants.scale = {2.0f / static_cast<float>(width), 2.0f / static_cast<float>(height)};
    constants.translate = {-1.0f, -1.0f};
    return constants;
}

inline rhi::GraphicsPipelineDesc DescribeUIRasterPipeline(const rhi::GraphicsRenderingSignature &target, bool world,
                                                          bool alwaysOnTop = false)
{
    if (target.colorFormatCount != 1 || (world && target.depthFormat == rhi::PixelFormat::Undefined))
        throw std::invalid_argument("UI requires one color attachment and World UI also requires depth");

    using rhi::VertexFormat;
    rhi::GraphicsPipelineDesc desc;
    desc.useDynamicRendering = true;
    desc.renderingSignature = target;
    desc.samples = target.samples;
    desc.colorTargetCount = 1;
    auto &color = desc.colorTargets[0];
    color.format = target.colorFormats[0];
    color.blendEnabled = true;
    color.alphaBlend = {rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSourceAlpha, rhi::BlendOperation::Add};
    desc.raster.cullMode = rhi::CullMode::None;
    desc.raster.frontFace = rhi::FrontFace::Clockwise;
    desc.depth = {world, false, alwaysOnTop ? rhi::CompareFunction::Always : rhi::CompareFunction::GreaterEqual};

    auto &input = desc.vertexInput;
    input.bufferCount = 1;
    if (world) {
        input.buffers[0].stride = sizeof(UIWorldVertex);
        input.attributeCount = 7;
        input.attributes = {{
            {0, 0, VertexFormat::Float32x3, offsetof(UIWorldVertex, position)},
            {1, 0, VertexFormat::Float32x2, offsetof(UIWorldVertex, uv)},
            {2, 0, VertexFormat::Float32x4, offsetof(UIWorldVertex, color)},
            {3, 0, VertexFormat::Float32x2, offsetof(UIWorldVertex, localPosition)},
            {4, 0, VertexFormat::Float32x3, offsetof(UIWorldVertex, anchor)},
            {5, 0, VertexFormat::Float32x3, offsetof(UIWorldVertex, localOffset)},
            {6, 0, VertexFormat::Float32, offsetof(UIWorldVertex, policy)},
        }};
    } else {
        input.buffers[0].stride = sizeof(UIQuadVertex);
        input.attributeCount = 3;
        input.attributes = {{
            {0, 0, VertexFormat::Float32x2, offsetof(UIQuadVertex, position)},
            {1, 0, VertexFormat::Float32x2, offsetof(UIQuadVertex, uv)},
            {2, 0, VertexFormat::Float32x4, offsetof(UIQuadVertex, color)},
        }};
    }
    return desc;
}

} // namespace infernux
