"""Slang bindings, preparation, and solver sources for particle contacts."""

def _contact_bindings_slang(set_index: int) -> str:
    set_index = int(set_index)
    return f"""
struct InxParticleContactRecord {{
    uint4 identity;
    float4 point_penetration;
    float4 normal_speed;
    float4 relative_velocity;
    float4 material;
    uint4 metadata;
    uint4 lifetime;
}};
struct InxParticleContactHashSlot {{
    InxAtomicKey key;
    uint4 value;
}};
struct InxParticleContactWorkItem {{
    uint4 identity;
    uint4 dispatch;
}};
struct InxParticleContactJoinState {{
    uint4 identity;
    uint4 context;
    uint4 state;
    uint4 lifetime;
}};
struct InxContactJoinStorage {{
    InxAtomicKey identity;
    InxAtomicStatus context;
    InxAtomicUint4 state;
    InxAtomicUint4 lifetime;
    [ForceInline][__ref] InxParticleContactJoinState load() {{
        InxParticleContactJoinState value;
        value.identity = identity.load(); value.context = context.load(); value.state = state.load();
        value.lifetime = lifetime.load();
        return value;
    }}
}};

[[vk::binding(0, {set_index})]] RWStructuredBuffer<InxParticleContactRecord> contact_records;
[[vk::binding(1, {set_index})]] RWStructuredBuffer<InxParticleContactHashSlot> contact_hash_slots;
[[vk::binding(2, {set_index})]] RWStructuredBuffer<Atomic<uint>> contact_particle_record_indices;
[[vk::binding(3, {set_index})]] RWStructuredBuffer<uint4> contact_particle_states;
[[vk::binding(4, {set_index})]] RWStructuredBuffer<InxParticleContactWorkItem> contact_work_items;
[[vk::binding(5, {set_index})]] RWStructuredBuffer<uint4> contact_dispatch_indirect;
[[vk::binding(6, {set_index})]] RWStructuredBuffer<Atomic<uint>> contact_counters_words;
[[vk::binding(7, {set_index})]] RWStructuredBuffer<Atomic<uint>> contact_continuation_snapshot_words;
[[vk::binding(8, {set_index})]] RWStructuredBuffer<InxContactJoinStorage> contact_continuation_join_states;

static const uint INX_CONTACTS_PER_PARTICLE = 8u;
static const uint INX_CONTACT_INVALID_INDEX = 0xffffffffu;
static const uint INX_CONTACT_JOIN_EMPTY = 0xffffffffu;
static const uint INX_CONTACT_JOIN_TOMBSTONE = 0xfffffffeu;
static const uint INX_CONTACT_WORK_COUNT_BITS = 5u;
static const uint INX_CONTACT_WORK_COUNT_MASK = 31u;

uint inx_contact_record_capacity() {{
    return min(pc.capacity * INX_CONTACTS_PER_PARTICLE, 65536u);
}}

uint inx_contact_hash_capacity() {{
    uint target = max(inx_contact_record_capacity() * 2u, 1u);
    uint capacity = 1u;
    while (capacity < target) capacity <<= 1u;
    return capacity;
}}

uint inx_contact_join_capacity() {{
    return uint(inx_buffer_count(contact_continuation_join_states));
}}

uint inx_contact_hash(uint4 key) {{
    uint value = key.x * 0x8da6b343u;
    value ^= key.y * 0xd8163841u;
    value ^= key.z * 0xcb1ab31fu;
    value ^= key.w * 0x165667b1u;
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    return value;
}}

uint inx_find_contact_record(uint page, uint4 key, uint4 lifetime) {{
    uint hash_capacity = inx_contact_hash_capacity();
    uint hash_mask = hash_capacity - 1u;
    uint hash_slot = inx_contact_hash(key) & hash_mask;
    for (uint probe = 0u; probe < hash_capacity; ++probe) {{
        uint physical_hash_slot = page * hash_capacity + hash_slot;
        uint4 candidate = contact_hash_slots[physical_hash_slot].key.load();
        if (candidate.x == INX_CONTACT_INVALID_INDEX)
            return INX_CONTACT_INVALID_INDEX;
        if (all((candidate == key))) {{
            uint record = contact_hash_slots[physical_hash_slot].value.x;
            if (all(contact_records[record].lifetime == lifetime)) return record;
        }}
        hash_slot = (hash_slot + 1u) & hash_mask;
    }}
    return INX_CONTACT_INVALID_INDEX;
}}

void inx_store_contact(uint particle_index, uint contact_order,
                       uint2 collider_id, uint4 collider_lifetime,
                       float3 world_point, float3 world_normal,
                       float3 world_relative_velocity, float world_penetration,
                       bool is_trigger, float4 material, float simulation_scale) {{
    if (particle_index >= pc.capacity) return;
    uint4 particle_state = contact_particle_states[particle_index];
    uint generation = states[particle_index].spawn_generation;
    if (particle_state.x != generation || particle_state.y != pc.simulation_step) {{
        particle_state = uint4(generation, pc.simulation_step, 0u, 0u);
        contact_particle_states[particle_index] = particle_state;
    }}

    uint contact_slot = particle_state.z;
    if (contact_slot >= INX_CONTACTS_PER_PARTICLE) {{
        if ((pc.diagnostic_flags & 1u) != 0u) {{
            contact_counters_words[0].add(1u);
            contact_counters_words[9].add(inx_contact_hash(uint4(collider_id, contact_order, 1u)));
        }}
        return;
    }}
    // Contact records use a bounded global sparse pool. Particle-local record
    // indices still preserve the eight stable slots, while allocation no
    // longer privileges particle indices below record_capacity / 8.
    uint record_capacity = inx_contact_record_capacity();
    uint local_record = contact_counters_words[4].add(1u);
    if (local_record >= record_capacity) {{
        if ((pc.diagnostic_flags & 1u) != 0u) {{
            contact_counters_words[0].add(1u);
            contact_counters_words[9].add(inx_contact_hash(uint4(collider_id, contact_order, 1u)));
        }}
        return;
    }}

    uint current_page = pc.simulation_step & 1u;
    uint record_index = current_page * record_capacity + local_record;
    float3 transformed_normal =
        mul(transpose(float3x3(transforms.simulation_to_world)), world_normal);
    float normal_length = length(transformed_normal);
    float3 simulation_normal = normal_length > 1.0e-6
        ? transformed_normal / normal_length
        : float3(0.0, 1.0, 0.0);
    float3 simulation_point =
        (mul(transforms.world_to_simulation, float4(world_point, 1.0))).xyz;
    float3 simulation_relative_velocity =
        (mul(transforms.world_to_simulation, float4(world_relative_velocity, 0.0))).xyz;
    float simulation_penetration =
        world_penetration / max(simulation_scale, 1.0e-6);

    contact_records[record_index].identity =
        uint4(particle_index, generation, collider_id.x, collider_id.y);
    contact_records[record_index].point_penetration =
        float4(simulation_point, simulation_penetration);
    contact_records[record_index].normal_speed = float4(
        simulation_normal,
        dot(simulation_relative_velocity, simulation_normal));
    contact_records[record_index].relative_velocity =
        float4(simulation_relative_velocity, 0.0);
    contact_records[record_index].material = material;
    contact_records[record_index].metadata =
        uint4(is_trigger ? 1u : 0u, pc.simulation_step, contact_slot, 0u);
    contact_records[record_index].lifetime = collider_lifetime;

    uint index_base = current_page * pc.capacity * INX_CONTACTS_PER_PARTICLE
        + particle_index * INX_CONTACTS_PER_PARTICLE;
    contact_particle_record_indices[index_base + contact_slot].store(record_index);
    particle_state.z = contact_slot + 1u;
    contact_particle_states[particle_index] = particle_state;
    if ((pc.diagnostic_flags & 1u) != 0u) {{
        contact_counters_words[6].max(contact_slot + 1u);
        contact_counters_words[8].add(inx_contact_hash(uint4(collider_id, contact_slot, 0u)));
        contact_counters_words[10].min(particle_index);
        contact_counters_words[11].max(particle_index);
        if (contact_slot == 1u)
            contact_counters_words[7].add(1u);
    }}
}}
"""


def _contact_prepare_main() -> str:
    return """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    if (!inx_current_emitter_playing()) return;
    uint particle_index = inx_dispatch_id.x;
    uint current_page = pc.simulation_step & 1u;
    bool reset_all = (pc.diagnostic_flags & 4u) != 0u;
    if (particle_index < pc.capacity) {
        if (reset_all) {
            contact_particle_states[particle_index] =
                uint4(INX_CONTACT_INVALID_INDEX, 0u, 0u, 0u);
            for (uint page = 0u; page < 2u; ++page) {
                uint page_base = page * pc.capacity * INX_CONTACTS_PER_PARTICLE
                    + particle_index * INX_CONTACTS_PER_PARTICLE;
                for (uint slot = 0u; slot < INX_CONTACTS_PER_PARTICLE; ++slot)
                    contact_particle_record_indices[page_base + slot].store(INX_CONTACT_INVALID_INDEX);
            }
        } else {
            uint4 previous_state = contact_particle_states[particle_index];
            uint particle_generation = states[particle_index].spawn_generation;
            uint previous_count = previous_state.x == particle_generation
                && previous_state.y + 1u == pc.simulation_step
                ? min(previous_state.z, INX_CONTACTS_PER_PARTICLE)
                : 0u;
            contact_particle_states[particle_index] = uint4(
                particle_generation, pc.simulation_step, 0u, previous_count);

            uint current_base = current_page * pc.capacity * INX_CONTACTS_PER_PARTICLE
                + particle_index * INX_CONTACTS_PER_PARTICLE;
            for (uint slot = 0u; slot < INX_CONTACTS_PER_PARTICLE; ++slot)
                contact_particle_record_indices[current_base + slot].store(INX_CONTACT_INVALID_INDEX);
        }

    }

    if (reset_all && particle_index < inx_contact_join_capacity()) {
        contact_continuation_join_states[particle_index].identity.store(uint4(INX_CONTACT_JOIN_EMPTY));
        contact_continuation_join_states[particle_index].context.store(uint4(0u));
        contact_continuation_join_states[particle_index].state.store(uint4(0u));
        contact_continuation_join_states[particle_index].lifetime.store(uint4(0u));
    }

    uint hash_capacity = inx_contact_hash_capacity();
    if (particle_index < hash_capacity) {
        uint first_page = reset_all ? 0u : current_page;
        uint page_count = reset_all ? 2u : 1u;
        for (uint page_offset = 0u; page_offset < page_count; ++page_offset) {
            uint hash_slot = (first_page + page_offset) * hash_capacity + particle_index;
            contact_hash_slots[hash_slot].key.store(uint4(INX_CONTACT_INVALID_INDEX));
            contact_hash_slots[hash_slot].value = uint4(0u);
        }
    }

    if (particle_index == 0u) {
        contact_counters_words[0].store(0u);
        contact_counters_words[1].store(0u);
        contact_counters_words[2].store(pc.simulation_step);
        contact_counters_words[4].store(0u);
        contact_counters_words[5].store(0u);
        contact_counters_words[6].store(0u);
        contact_counters_words[7].store(0u);
        contact_counters_words[8].store(0u);
        contact_counters_words[9].store(0u);
        contact_counters_words[10].store(INX_CONTACT_INVALID_INDEX);
        contact_counters_words[11].store(0u);
        if (reset_all)
            contact_counters_words[3].store(pc.simulation_step + 1u);
        contact_dispatch_indirect[0] = uint4(
            (pc.capacity + 255u) / 256u, 1u, 1u, 0u);
    }
}
"""


def _contact_solve_main() -> str:
    return """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    if (!inx_current_emitter_playing()) return;
    uint particle_index = inx_dispatch_id.x;
    if (particle_index >= pc.capacity) return;

    uint4 particle_state = contact_particle_states[particle_index];
    uint generation = states[particle_index].spawn_generation;
    if (particle_state.x != generation || particle_state.y != pc.simulation_step)
        return;

    uint current_page = pc.simulation_step & 1u;
    uint previous_page = current_page ^ 1u;
    uint record_capacity = inx_contact_record_capacity();
    uint hash_capacity = inx_contact_hash_capacity();
    uint hash_mask = hash_capacity - 1u;
    uint index_base = current_page * pc.capacity * INX_CONTACTS_PER_PARTICLE
        + particle_index * INX_CONTACTS_PER_PARTICLE;
    uint contact_count = min(particle_state.z, INX_CONTACTS_PER_PARTICLE);
    for (uint contact_slot = 0u; contact_slot < contact_count; ++contact_slot) {
        uint record_index = contact_particle_record_indices[index_base + contact_slot].load();
        if (record_index == INX_CONTACT_INVALID_INDEX) continue;
        uint4 key = contact_records[record_index].identity;
        uint previous_record = inx_find_contact_record(previous_page, key, contact_records[record_index].lifetime);
        contact_records[record_index].metadata.w =
            previous_record != INX_CONTACT_INVALID_INDEX
                ? contact_records[previous_record].metadata.w
                : pc.simulation_step; // Exact entered-step episode within the uint32 step domain.
        uint hash_slot = inx_contact_hash(key) & hash_mask;
        for (uint probe = 0u; probe < hash_capacity; ++probe) {
            uint physical_hash_slot = current_page * hash_capacity + hash_slot;
            uint owner = contact_hash_slots[physical_hash_slot].key.x.compareExchange(INX_CONTACT_INVALID_INDEX, key.x);
            if (owner == INX_CONTACT_INVALID_INDEX || owner == key.x) {
                if (owner == INX_CONTACT_INVALID_INDEX)
                    contact_hash_slots[physical_hash_slot].key.store_tail(key.yzw);
                if (all((contact_hash_slots[physical_hash_slot].key.load() == key))
                    && (owner == INX_CONTACT_INVALID_INDEX
                        || all(contact_records[contact_hash_slots[physical_hash_slot].value.x].lifetime
                               == contact_records[record_index].lifetime))) {
                    contact_hash_slots[physical_hash_slot].value = uint4(
                        record_index,
                        pc.simulation_step,
                        contact_slot,
                        contact_records[record_index].metadata.x);
                    break;
                }
            }
            hash_slot = (hash_slot + 1u) & hash_mask;
            if (probe + 1u == hash_capacity
                && (pc.diagnostic_flags & 1u) != 0u)
                contact_counters_words[0].add(1u);
        }
    }

    // Count this particle's lifecycle work before reserving one contiguous
    // range from the bounded global pool. The packed range stays on the
    // per-particle contact state, so dispatch remains one invocation per
    // particle and executes Enter, Stay, Exit in stable collider order.
    uint work_capacity = record_capacity * 2u;
    uint work_count = 0u;
    uint previous_count = min(particle_state.w, INX_CONTACTS_PER_PARTICLE);
    uint previous_base = previous_page * pc.capacity * INX_CONTACTS_PER_PARTICLE
        + particle_index * INX_CONTACTS_PER_PARTICLE;

    for (uint lifecycle = 0u; lifecycle < 2u; ++lifecycle) {
        for (uint contact_slot = 0u; contact_slot < contact_count; ++contact_slot) {
            uint record_index = contact_particle_record_indices[index_base + contact_slot].load();
            if (record_index == INX_CONTACT_INVALID_INDEX) continue;
            uint4 key = contact_records[record_index].identity;
            bool existed = inx_find_contact_record(previous_page, key, contact_records[record_index].lifetime)
                != INX_CONTACT_INVALID_INDEX;
            if ((lifecycle == 0u && existed) || (lifecycle == 1u && !existed))
                continue;
            ++work_count;
        }
    }

    for (uint contact_slot = 0u; contact_slot < previous_count; ++contact_slot) {
        uint record_index = contact_particle_record_indices[previous_base + contact_slot].load();
        if (record_index == INX_CONTACT_INVALID_INDEX) continue;
        uint4 key = contact_records[record_index].identity;
        if (inx_find_contact_record(current_page, key, contact_records[record_index].lifetime) != INX_CONTACT_INVALID_INDEX)
            continue;
        ++work_count;
    }

    uint work_base = work_count == 0u
        ? 0u
        : contact_counters_words[5].add(work_count);
    uint accepted_work_count = work_base < work_capacity
        ? min(work_count, work_capacity - work_base)
        : 0u;
    if (accepted_work_count < work_count
        && (pc.diagnostic_flags & 1u) != 0u)
        contact_counters_words[1].add(work_count - accepted_work_count);
    particle_state.w = (work_base << INX_CONTACT_WORK_COUNT_BITS)
        | accepted_work_count;
    contact_particle_states[particle_index] = particle_state;

    uint local_work = 0u;
    for (uint lifecycle = 0u;
         lifecycle < 2u && local_work < accepted_work_count;
         ++lifecycle) {
        for (uint contact_slot = 0u;
             contact_slot < contact_count && local_work < accepted_work_count;
             ++contact_slot) {
            uint record_index = contact_particle_record_indices[index_base + contact_slot].load();
            if (record_index == INX_CONTACT_INVALID_INDEX) continue;
            uint4 key = contact_records[record_index].identity;
            bool existed = inx_find_contact_record(previous_page, key, contact_records[record_index].lifetime)
                != INX_CONTACT_INVALID_INDEX;
            if ((lifecycle == 0u && existed) || (lifecycle == 1u && !existed))
                continue;
            uint work_index = work_base + local_work++;
            contact_work_items[work_index].identity = key;
            contact_work_items[work_index].dispatch = uint4(
                lifecycle, record_index, pc.simulation_step,
                contact_records[record_index].metadata.w);
        }
    }
    for (uint contact_slot = 0u;
         contact_slot < previous_count && local_work < accepted_work_count;
         ++contact_slot) {
        uint record_index = contact_particle_record_indices[previous_base + contact_slot].load();
        if (record_index == INX_CONTACT_INVALID_INDEX) continue;
        uint4 key = contact_records[record_index].identity;
        if (inx_find_contact_record(current_page, key, contact_records[record_index].lifetime) != INX_CONTACT_INVALID_INDEX)
            continue;
        uint work_index = work_base + local_work++;
        contact_work_items[work_index].identity = key;
        contact_work_items[work_index].dispatch = uint4(
            2u, record_index, pc.simulation_step,
            contact_records[record_index].metadata.w);
    }
}
"""
