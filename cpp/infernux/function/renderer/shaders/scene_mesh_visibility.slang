// Candidate and tile order belong to the scene draw plan. Each tile contains
// at most 64 consecutive candidates from one batch. Each batch reserves its
// candidate count in visible_sources, so batches never write overlapping ranges.
struct SceneCandidate {
    float4 bounds_min;
    float4 bounds_max;
    uint4 source;
};

struct SceneBatch {
    uint first_tile;
    uint tile_count;
    uint first_visible;
    uint index_count;
    uint first_index;
    int base_vertex;
};

struct SceneVisibilityView {
    float4 planes[6];
    uint layer_mask;
    uint plane_mask;
    uint tile_count;
    uint batch_count;
    uint tile_groups_x;
    uint batch_groups_x;
    uint has_device_bounds;
    uint instance_count;
    uint instance_groups_x;
    uint pose_first_model;
    uint pose_prev_first_model;
    uint pose_first_bounds;
};

[[vk::binding(0, 0)]] ConstantBuffer<SceneVisibilityView> view;
[[vk::binding(1, 0)]] StructuredBuffer<SceneCandidate> candidates;
[[vk::binding(2, 0)]] StructuredBuffer<SceneBatch> batches;
[[vk::binding(3, 0)]] StructuredBuffer<uint2> tiles; // First candidate, count
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> candidate_ranks;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint2> tile_visibility;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> visible_sources;
[[vk::binding(7, 0)]] RWByteAddressBuffer draw_arguments;
[[vk::binding(8, 0)]] StructuredBuffer<uint4> pose_range; // First tile, tile count, groups X
struct PoseBounds { float4 minimum; float4 maximum; };
[[vk::binding(9, 0)]] StructuredBuffer<PoseBounds> pose_bounds;

struct InstanceSeed {
    float4 model[3];
    float4 previous[3];
    uint4 object;
    uint4 pose;
};
[[vk::binding(10, 0)]] StructuredBuffer<InstanceSeed> instance_seeds;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4> instance_models;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint4> instance_skins;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint4> instance_aux;

[shader("compute")]
[numthreads(64, 1, 1)]
void initialize_instances(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint index = (group.x + group.y * view.instance_groups_x) * 64u + lane;
    if (index >= view.instance_count)
        return;
    InstanceSeed seed = instance_seeds[index];
    for (uint column = 0; column < 4u; ++column) {
        float w = column == 3u ? 1.0 : 0.0;
        instance_models[index * 4u + column] = float4(seed.model[0][column], seed.model[1][column], seed.model[2][column], w);
        instance_aux[index * 6u + column] = asuint(float4(seed.previous[0][column], seed.previous[1][column], seed.previous[2][column], w));
    }
    instance_skins[index] = uint4(0u);
    uint4 object = seed.object;
    uint4 pose = seed.pose;
    if ((object.z & 4u) != 0u && (view.pose_first_bounds & 0x80000000u) != 0u) {
        if ((view.pose_prev_first_model & 0x80000000u) != 0u)
            object.z |= 1u;
        else
            object.z &= ~1u;
        pose.x += view.pose_first_model;
        pose.y += view.pose_prev_first_model & 0x7fffffffu;
        pose.z += view.pose_first_bounds & 0x7fffffffu;
    }
    instance_aux[index * 6u + 4u] = object;
    instance_aux[index * 6u + 5u] = pose;
}

static const uint tile_size = 64u;
static const uint lanes_per_mask = 8u;
static const uint masks_per_tile = tile_size / lanes_per_mask;
static const uint absent = 0xffffffffu;
groupshared uint visible_lanes[tile_size];
groupshared uint visible_masks[masks_per_tile];

bool is_visible(SceneCandidate candidate) {
    if ((view.layer_mask & candidate.source.y) == 0u)
        return false;
    if (view.plane_mask == 0u || candidate.source.z == 0u)
        return true;
    for (uint plane_index = 0; plane_index < 6u; ++plane_index) {
        if ((view.plane_mask & (1u << plane_index)) == 0u)
            continue;
        float4 plane = view.planes[plane_index];
        float3 corner = select(plane.xyz >= 0.0, candidate.bounds_max.xyz, candidate.bounds_min.xyz);
        if (dot(plane.xyz, corner) + plane.w < 0.0)
            return false;
    }
    return true;
}

void compact_tile(uint tile_index, uint lane, uint2 tile, bool visible) {
    visible_lanes[lane] = visible ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    // Build ordered bit masks with shared memory so the scan does not depend on subgroup width.
    if (lane < masks_per_tile) {
        uint first_lane = lane * lanes_per_mask;
        uint mask = 0u;
        if (first_lane < tile.y) {
            [unroll]
            for (uint bit = 0u; bit < lanes_per_mask; ++bit)
                mask |= visible_lanes[first_lane + bit] << bit;
        }
        visible_masks[lane] = mask;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        uint count = 0u;
        for (uint block = 0u; block * lanes_per_mask < tile.y; ++block)
            count += countbits(visible_masks[block]);
        tile_visibility[tile_index] = uint2(count, 0u);
    }
    if (lane < tile.y) {
        uint rank = absent;
        if (visible) {
            uint mask_index = lane / lanes_per_mask;
            uint lower_lanes = (1u << (lane % lanes_per_mask)) - 1u;
            rank = countbits(visible_masks[mask_index] & lower_lanes);
            for (uint block = 0u; block < mask_index; ++block)
                rank += countbits(visible_masks[block]);
        }
        candidate_ranks[tile.x + lane] = rank;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void classify_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint tile_index = group.x + group.y * view.tile_groups_x;
    if (tile_index >= view.tile_count)
        return;
    // A wholly device-owned tile is dispatched with its own bounds buffer.
    uint2 tile = tiles[tile_index];
    if (view.has_device_bounds != 0u && candidates[tile.x].source.z == 2u)
        return;
    bool visible = false;
    if (lane < tile.y)
        visible = is_visible(candidates[tile.x + lane]);
    compact_tile(tile_index, lane, tile, visible);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void classify_pose_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint4 range = pose_range[0];
    uint tile_offset = group.x + group.y * range.z;
    if (tile_offset >= range.y)
        return;
    uint tile_index = range.x + tile_offset;
    uint2 tile = tiles[tile_index];
    bool visible = false;
    if (lane < tile.y) {
        SceneCandidate candidate = candidates[tile.x + lane];
        if (view.plane_mask != 0u && (view.layer_mask & candidate.source.y) != 0u) {
            PoseBounds bounds = pose_bounds[(view.pose_first_bounds & 0x7fffffffu) + candidate.source.w];
            candidate.bounds_min = bounds.minimum;
            candidate.bounds_max = bounds.maximum;
            // Invalid bounds keep the instance available for the graphics pass.
            candidate.source.z = all(bounds.minimum.xyz <= bounds.maximum.xyz) ? 1u : 0u;
        }
        visible = is_visible(candidate);
    }
    compact_tile(tile_index, lane, tile, visible);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_draws(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint batch_index = (group.x + group.y * view.batch_groups_x) * tile_size + lane;
    if (batch_index >= view.batch_count)
        return;
    SceneBatch batch = batches[batch_index];
    uint count = 0;
    for (uint tile_index = batch.first_tile; tile_index < batch.first_tile + batch.tile_count; ++tile_index) {
        uint tile_count = tile_visibility[tile_index].x;
        tile_visibility[tile_index] = uint2(tile_count, batch.first_visible + count);
        count += tile_count;
    }

    uint address = batch_index * 20u;
    draw_arguments.Store4(address, uint4(batch.index_count, count, batch.first_index, asuint(batch.base_vertex)));
    // The encoder binds this batch's visible-source range. Both backends use
    // instance IDs relative to that range, including WebGPU without the optional feature.
    draw_arguments.Store(address + 16u, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scatter_visible_sources(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint tile_index = group.x + group.y * view.tile_groups_x;
    if (tile_index >= view.tile_count)
        return;
    uint2 tile = tiles[tile_index];
    if (lane < tile.y) {
        uint candidate_index = tile.x + lane;
        uint rank = candidate_ranks[candidate_index];
        if (rank != absent)
            visible_sources[tile_visibility[tile_index].y + rank] = candidates[candidate_index].source.x;
    }
}
