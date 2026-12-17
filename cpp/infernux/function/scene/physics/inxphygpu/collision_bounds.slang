// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

struct LocalBound
{
    float4 center;
    float4 halfExtent;
    float4 radii; // bounding radius, margin + gap, max explicit pair margin + gap, uses distance sensor
    uint4 geometry; // type, body row, collision type mask, collision affinity mask
};

struct ProjectedBound
{
    float4 originRadius;
    float4 centerUpper;
    float4 aabbHalfMargin;
    uint4 geometry;
    float4 axisX;
    float4 axisY;
    float4 axisZ;
};

struct MeshSpeculativeMotion
{
    float4 advanceRadius; // COM displacement and angular travel bound in metres.
    float4 spinActive; // World-space rotation increment and enabled flag.
    float4 centerStatic; // Initial world COM and immutable-support flag.
};
