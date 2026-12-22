// Per-world numerical joint lifetime. Authored topology remains resident after break.
#pragma once

[[vk::binding(50, 0)]] RWStructuredBuffer<uint4> sceneJointState;
// One transient capture record keeps watched row emission within the WebGPU
// storage binding budget: a span followed by the twelve force/couple bases.
[[vk::binding(51, 0)]] RWStructuredBuffer<float4> sceneJointRows;
[[vk::binding(53, 0)]] StructuredBuffer<uint4> sceneJointWatch;
[[vk::binding(54, 0)]] RWStructuredBuffer<float4> sceneJointReaction;
static const uint SceneJointReactionRows = 12u;
static const uint SceneJointCaptureWords = 1u + 2u * SceneJointReactionRows;

void writeSceneJointSpan(uint index, uint4 span)
{
    sceneJointRows[index * SceneJointCaptureWords] = asfloat(span);
}

uint4 readSceneJointSpan(uint index)
{
    return asuint(sceneJointRows[index * SceneJointCaptureWords]);
}

bool watchedSceneJoint(uint index)
{
    const uint4 watch = sceneJointWatch[index];
    return any(asfloat(watch.xy) > 0.0) || watch.z != 0u;
}

void writeSceneJointBasis(uint index, uint ordinal, float3 force, float3 couple)
{
    const uint base = index * SceneJointCaptureWords + 1u + 2u * ordinal;
    sceneJointRows[base] = float4(force, 0.0);
    sceneJointRows[base + 1u] = float4(couple, 0.0);
}
