"""Slang bindings and scheduler stages for suspended particle kernels."""

from ._gpu_shader_prelude import _COMPUTE_COMMON


def _continuation_bindings_slang(
    set_index: int, *, contact_context: bool = False
) -> str:
    set_index = int(set_index)
    contact_snapshot_store = (
        """
void inx_store_continuation_context(uint continuation_record_index) {
    if (inx_continuation_context_kind != 1u
        || inx_continuation_context_record_index == INX_CONTINUATION_INVALID_INDEX)
        return;
    InxParticleContactRecord source =
        contact_records[inx_continuation_context_record_index];
    uint base = continuation_record_index * 28u;
    contact_continuation_snapshot_words[base + 0u].store(source.identity.x);
    contact_continuation_snapshot_words[base + 1u].store(source.identity.y);
    contact_continuation_snapshot_words[base + 2u].store(source.identity.z);
    contact_continuation_snapshot_words[base + 3u].store(source.identity.w);
    contact_continuation_snapshot_words[base + 4u].store(asuint(source.point_penetration.x));
    contact_continuation_snapshot_words[base + 5u].store(asuint(source.point_penetration.y));
    contact_continuation_snapshot_words[base + 6u].store(asuint(source.point_penetration.z));
    contact_continuation_snapshot_words[base + 7u].store(asuint(source.point_penetration.w));
    contact_continuation_snapshot_words[base + 8u].store(asuint(source.normal_speed.x));
    contact_continuation_snapshot_words[base + 9u].store(asuint(source.normal_speed.y));
    contact_continuation_snapshot_words[base + 10u].store(asuint(source.normal_speed.z));
    contact_continuation_snapshot_words[base + 11u].store(asuint(source.normal_speed.w));
    contact_continuation_snapshot_words[base + 12u].store(asuint(source.relative_velocity.x));
    contact_continuation_snapshot_words[base + 13u].store(asuint(source.relative_velocity.y));
    contact_continuation_snapshot_words[base + 14u].store(asuint(source.relative_velocity.z));
    contact_continuation_snapshot_words[base + 15u].store(asuint(source.relative_velocity.w));
    contact_continuation_snapshot_words[base + 16u].store(asuint(source.material.x));
    contact_continuation_snapshot_words[base + 17u].store(asuint(source.material.y));
    contact_continuation_snapshot_words[base + 18u].store(asuint(source.material.z));
    contact_continuation_snapshot_words[base + 19u].store(asuint(source.material.w));
    contact_continuation_snapshot_words[base + 20u].store(source.metadata.x);
    contact_continuation_snapshot_words[base + 21u].store(source.metadata.y);
    contact_continuation_snapshot_words[base + 22u].store(source.metadata.z);
    contact_continuation_snapshot_words[base + 23u].store(source.metadata.w);
    contact_continuation_snapshot_words[base + 24u].store(source.lifetime.x);
    contact_continuation_snapshot_words[base + 25u].store(source.lifetime.y);
    contact_continuation_snapshot_words[base + 26u].store(source.lifetime.z);
    contact_continuation_snapshot_words[base + 27u].store(source.lifetime.w);
}
"""
        if contact_context
        else """
void inx_store_continuation_context(uint continuation_record_index) {
}
"""
    )
    contact_join_functions = (
        """
uint inx_contact_join_hash(uint4 identity, uint3 context) {
    uint value = inx_contact_hash(identity);
    value ^= context.x * 0x9e3779b9u;
    value ^= context.y * 0x85ebca6bu;
    value ^= context.z * 0xc2b2ae35u;
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    return value;
}

bool inx_contact_join_key_matches(
    uint slot_index, uint4 identity, uint3 context
) {
    InxParticleContactJoinState slot =
        contact_continuation_join_states[slot_index].load();
    return slot.context.w == 1u
        && all((slot.identity == identity))
        && all((slot.context.xyz == context))
        && all(slot.lifetime == inx_continuation_context_lifetime);
}

bool inx_contact_join_slot_stale(uint slot_index) {
    InxParticleContactJoinState slot =
        contact_continuation_join_states[slot_index].load();
    if (slot.context.w != 1u) return false;
    uint owner = slot.identity.x;
    return owner >= continuation_counters_words[17].load()
        || states[owner].spawn_generation != slot.identity.y
        || (states[owner].lifecycle_flags & INX_PARTICLE_ALIVE) == 0u
        || slot.context.z != continuation_counters_words[8].load();
}

bool inx_contact_join_find(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    bool create,
    out uint slot_index
) {
    slot_index = 0u;
    slot_index = INX_CONTINUATION_INVALID_INDEX;
    uint capacity = inx_contact_join_capacity();
    if (capacity == 0u) return false;
    uint4 identity = uint4(
        particle_index, particle_generation,
        inx_continuation_context_identity_low,
        inx_continuation_context_identity_high);
    uint3 context = uint3(
        inx_continuation_context_generation,
        join_index,
        continuation_counters_words[8].load());
    uint mask = capacity - 1u;
    uint candidate = inx_contact_join_hash(identity, context) & mask;
    for (uint probe = 0u; probe < capacity; ++probe) {
        uint owner = contact_continuation_join_states[candidate].identity.x.add(0u);
        if (owner == INX_CONTACT_JOIN_EMPTY
            || owner == INX_CONTACT_JOIN_TOMBSTONE) {
            if (!create) {
                if (owner == INX_CONTACT_JOIN_EMPTY) return false;
                candidate = (candidate + 1u) & mask;
                continue;
            }
            uint observed = contact_continuation_join_states[candidate].identity.x.compareExchange(owner, particle_index);
            if (observed == owner) {
                contact_continuation_join_states[candidate].context.w.exchange(0u);
                contact_continuation_join_states[candidate].identity.store_tail(identity.yzw);
                contact_continuation_join_states[candidate].context.store_head(context);
                contact_continuation_join_states[candidate].state.store(uint4(0u));
                contact_continuation_join_states[candidate].lifetime.store(inx_continuation_context_lifetime);
                DeviceMemoryBarrier();
                contact_continuation_join_states[candidate].context.w.exchange(1u);
                slot_index = candidate;
                return true;
            }
            owner = observed;
        }
        if (owner == particle_index) {
            for (uint spin = 0u; spin < 16u; ++spin) {
                if (contact_continuation_join_states[candidate].context.w.add(0u) == 1u)
                    break;
                DeviceMemoryBarrier();
            }
            if (inx_contact_join_key_matches(candidate, identity, context)) {
                slot_index = candidate;
                return true;
            }
        }
        if (owner != INX_CONTACT_JOIN_EMPTY
            && owner != INX_CONTACT_JOIN_TOMBSTONE
            && inx_contact_join_slot_stale(candidate)) {
            contact_continuation_join_states[candidate].context.w.exchange(0u);
            DeviceMemoryBarrier();
            if (contact_continuation_join_states[candidate].identity.x.compareExchange(owner, INX_CONTACT_JOIN_TOMBSTONE) == owner) {
                continue;
            }
        }
        candidate = (candidate + 1u) & mask;
    }
    return false;
}

uint inx_contact_continuation_join_begin(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint expected_mask
) {
    if (particle_index >= continuation_counters_words[17].load()
        || join_index >= continuation_counters_words[15].load()
        || expected_mask == 0u)
        return 0u;
    uint slot_index;
    if (!inx_contact_join_find(
            particle_index, particle_generation, join_index, true, slot_index))
        return 0u;
    uint token = contact_continuation_join_states[slot_index].state.x.add(0u);
    if (token != 0u) return token;
    uint replacement = continuation_counters_words[18].add(1u);
    if (replacement == 0u)
        replacement = continuation_counters_words[18].add(1u);
    uint observed = contact_continuation_join_states[slot_index].state.x.compareExchange(0u, replacement);
    if (observed != 0u) return observed;
    contact_continuation_join_states[slot_index].state.y.exchange(expected_mask);
    contact_continuation_join_states[slot_index].state.z.exchange(0u);
    DeviceMemoryBarrier();
    return replacement;
}

bool inx_contact_continuation_join_has_arrived(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint arrival_bit
) {
    uint slot_index;
    return inx_contact_join_find(
            particle_index, particle_generation, join_index, false, slot_index)
        && contact_continuation_join_states[slot_index].state.x.add(0u) != 0u
        && (contact_continuation_join_states[slot_index].state.z.add(0u)
            & arrival_bit) != 0u;
}

bool inx_contact_continuation_join_arrive(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint branch_token,
    uint expected_mask,
    uint arrival_mask
) {
    if (arrival_mask == 0u) return false;
    uint token = branch_token;
    if (token == 0u)
        token = inx_contact_continuation_join_begin(
            particle_index, particle_generation, join_index, expected_mask);
    if (token == 0u) return false;
    uint slot_index;
    if (!inx_contact_join_find(
            particle_index, particle_generation, join_index, false, slot_index)
        || contact_continuation_join_states[slot_index].state.x.add(0u) != token)
        return false;
    uint expected = contact_continuation_join_states[slot_index].state.y.add(0u);
    uint accepted = arrival_mask & expected;
    uint previous = contact_continuation_join_states[slot_index].state.z.or(accepted);
    uint combined = previous | accepted;
    if ((combined & expected) != expected || (previous & expected) == expected)
        return false;
    if (contact_continuation_join_states[slot_index].state.x.compareExchange(token, 0u) != token)
        return false;
    contact_continuation_join_states[slot_index].state.y.exchange(0u);
    contact_continuation_join_states[slot_index].state.z.exchange(0u);
    DeviceMemoryBarrier();
    contact_continuation_join_states[slot_index].context.w.exchange(0u);
    contact_continuation_join_states[slot_index].identity.x.exchange(INX_CONTACT_JOIN_TOMBSTONE);
    return true;
}
"""
        if contact_context
        else """
uint inx_contact_continuation_join_begin(
    uint particle_index, uint particle_generation,
    uint join_index, uint expected_mask
) {
    return inx_particle_continuation_join_begin(
        particle_index, particle_generation, join_index, expected_mask);
}
bool inx_contact_continuation_join_has_arrived(
    uint particle_index, uint particle_generation,
    uint join_index, uint arrival_bit
) {
    return inx_particle_continuation_join_has_arrived(
        particle_index, particle_generation, join_index, arrival_bit);
}
bool inx_contact_continuation_join_arrive(
    uint particle_index, uint particle_generation, uint join_index,
    uint branch_token, uint expected_mask, uint arrival_mask
) {
    return inx_particle_continuation_join_arrive(
        particle_index, particle_generation, join_index,
        branch_token, expected_mask, arrival_mask);
}
"""
    )
    return f"""
[[vk::binding(0, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_record_words;
[[vk::binding(1, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_free_records;
[[vk::binding(2, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_ready_records;
[[vk::binding(3, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_active_records_a;
[[vk::binding(4, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_active_records_b;
[[vk::binding(5, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_counters_words;
[[vk::binding(6, {set_index})]] RWStructuredBuffer<Atomic<uint>> ParticleContinuationClassifyIndirect_words;
[[vk::binding(7, {set_index})]] RWStructuredBuffer<Atomic<uint>> ParticleContinuationDispatchIndirect_words;
[[vk::binding(8, {set_index})]] RWStructuredBuffer<Atomic<uint>> continuation_lane_slots;
[[vk::binding(9, {set_index})]] RWStructuredBuffer<InxAtomicUint4> continuation_join_states;

static const uint INX_CONTINUATION_FLAG_SECONDS = 1u;
static const uint INX_CONTINUATION_FLAG_UNTIL_FRAMES = 2u;
static const uint INX_CONTINUATION_FLAG_UNTIL_SECONDS = 4u;
static const uint INX_CONTINUATION_INVALID_INDEX = 0xffffffffu;
static const uint INX_CONTINUATION_CONTEXT_CONTACT = 1u;

static uint inx_continuation_context_kind = 0u;
static uint inx_continuation_context_lifecycle = 0u;
static uint inx_continuation_context_generation = 0u;
static uint inx_continuation_context_identity_low = 0u;
static uint inx_continuation_context_identity_high = 0u;
static uint4 inx_continuation_context_lifetime = uint4(0u);
static uint inx_continuation_context_record_index = INX_CONTINUATION_INVALID_INDEX;
static uint inx_last_continuation_record_index = INX_CONTINUATION_INVALID_INDEX;

{contact_snapshot_store}

uint inx_continuation_record_base(uint record_index) {{
    return record_index * continuation_counters_words[13].load();
}}

uint inx_continuation_linear_index() {{
    return inx_dispatch_id.x
         + inx_dispatch_id.y * WorkgroupCount().x * uint3(256, 1, 1).x;
}}

bool inx_continuation_lane_pending(uint particle_index, uint lane_index) {{
    if (particle_index >= continuation_counters_words[17].load()
        || lane_index >= continuation_counters_words[14].load()) return false;
    uint slot = particle_index * continuation_counters_words[14].load() + lane_index;
    return continuation_lane_slots[slot].add(0u) != 0u;
}}

uint inx_continuation_join_state_index(uint particle_index, uint join_index) {{
    return particle_index * continuation_counters_words[15].load() + join_index;
}}

uint inx_particle_continuation_join_begin(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint expected_mask
) {{
    if (particle_index >= continuation_counters_words[17].load()
        || join_index >= continuation_counters_words[15].load()
        || expected_mask == 0u) return 0u;
    uint state_index = inx_continuation_join_state_index(particle_index, join_index);
    uint token = continuation_join_states[state_index].x.add(0u);
    uint generation = continuation_join_states[state_index].w.add(0u);
    if (token != 0u && generation == particle_generation) return token;

    uint replacement = continuation_counters_words[18].add(1u);
    if (replacement == 0u) {{
        replacement = continuation_counters_words[18].add(1u);
    }}
    uint observed = continuation_join_states[state_index].x.compareExchange(token, replacement);
    if (observed != token) return observed;
    continuation_join_states[state_index].y.exchange(expected_mask);
    continuation_join_states[state_index].z.exchange(0u);
    continuation_join_states[state_index].w.exchange(particle_generation);
    DeviceMemoryBarrier();
    return replacement;
}}

bool inx_particle_continuation_join_has_arrived(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint arrival_bit
) {{
    if (particle_index >= continuation_counters_words[17].load()
        || join_index >= continuation_counters_words[15].load()) return false;
    uint state_index = inx_continuation_join_state_index(particle_index, join_index);
    return continuation_join_states[state_index].x.add(0u) != 0u
        && continuation_join_states[state_index].w.add(0u) == particle_generation
        && (continuation_join_states[state_index].z.add(0u) & arrival_bit) != 0u;
}}

bool inx_particle_continuation_join_arrive(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint branch_token,
    uint expected_mask,
    uint arrival_mask
) {{
    if (arrival_mask == 0u) return false;
    uint token = branch_token;
    if (token == 0u) {{
        token = inx_particle_continuation_join_begin(
            particle_index, particle_generation, join_index, expected_mask
        );
    }}
    if (token == 0u
        || particle_index >= continuation_counters_words[17].load()
        || join_index >= continuation_counters_words[15].load()) return false;
    uint state_index = inx_continuation_join_state_index(particle_index, join_index);
    if (continuation_join_states[state_index].x.add(0u) != token
        || continuation_join_states[state_index].w.add(0u) != particle_generation) {{
        return false;
    }}
    uint expected = continuation_join_states[state_index].y.add(0u);
    uint accepted = arrival_mask & expected;
    uint previous = continuation_join_states[state_index].z.or(accepted);
    uint combined = previous | accepted;
    if ((combined & expected) != expected || (previous & expected) == expected) {{
        return false;
    }}
    if (continuation_join_states[state_index].x.compareExchange(token, 0u) != token) {{
        return false;
    }}
    continuation_join_states[state_index].y.exchange(0u);
    continuation_join_states[state_index].z.exchange(0u);
    continuation_join_states[state_index].w.exchange(0u);
    return true;
}}

{contact_join_functions}

uint inx_continuation_join_begin(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint expected_mask
) {{
    if (inx_continuation_context_kind == INX_CONTINUATION_CONTEXT_CONTACT) {{
        return inx_contact_continuation_join_begin(
            particle_index, particle_generation, join_index, expected_mask);
    }}
    return inx_particle_continuation_join_begin(
        particle_index, particle_generation, join_index, expected_mask);
}}

bool inx_continuation_join_has_arrived(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint arrival_bit
) {{
    if (inx_continuation_context_kind == INX_CONTINUATION_CONTEXT_CONTACT) {{
        return inx_contact_continuation_join_has_arrived(
            particle_index, particle_generation, join_index, arrival_bit);
    }}
    return inx_particle_continuation_join_has_arrived(
        particle_index, particle_generation, join_index, arrival_bit);
}}

bool inx_continuation_join_arrive(
    uint particle_index,
    uint particle_generation,
    uint join_index,
    uint branch_token,
    uint expected_mask,
    uint arrival_mask
) {{
    if (inx_continuation_context_kind == INX_CONTINUATION_CONTEXT_CONTACT) {{
        return inx_contact_continuation_join_arrive(
            particle_index,
            particle_generation,
            join_index,
            branch_token,
            expected_mask,
            arrival_mask);
    }}
    return inx_particle_continuation_join_arrive(
        particle_index,
        particle_generation,
        join_index,
        branch_token,
        expected_mask,
        arrival_mask);
}}

uint inx_continuation_pop_free() {{
    uint observed = continuation_counters_words[0].add(0u);
    while (observed > 0u) {{
        uint prior = continuation_counters_words[0].compareExchange(observed, observed - 1u);
        if (prior == observed) return continuation_free_records[observed - 1u].load();
        observed = prior;
    }}
    return INX_CONTINUATION_INVALID_INDEX;
}}

void inx_continuation_push_free(uint record_index) {{
    uint destination = continuation_counters_words[0].add(1u);
    if (destination < continuation_counters_words[16].load()) {{
        continuation_free_records[destination].store(record_index);
    }} else {{
        continuation_counters_words[0].add(0xffffffffu);
        continuation_counters_words[4].add(1u);
    }}
}}

bool inx_continuation_append_active(uint record_index) {{
    bool write_a = (continuation_counters_words[10].load() & 1u) != 0u;
    uint destination = write_a
        ? continuation_counters_words[1].add(1u)
        : continuation_counters_words[2].add(1u);
    if (destination >= continuation_counters_words[16].load()) {{
        if (write_a) continuation_counters_words[1].add(0xffffffffu);
        else continuation_counters_words[2].add(0xffffffffu);
        return false;
    }}
    if (write_a) continuation_active_records_a[destination].store(record_index);
    else continuation_active_records_b[destination].store(record_index);
    return true;
}}

void inx_continuation_add_seconds(float seconds, out uint wake_low, out uint wake_high) {{
    wake_low = 0u;
    wake_high = 0u;
    float duration = max(seconds, 0.0);
    float high_chunks = floor(duration / 4.294967296);
    uint add_high = uint(min(high_chunks, 4294967040.0));
    float remainder = max(duration - high_chunks * 4.294967296, 0.0);
    uint add_low = uint(min(floor(remainder * 1000000000.0 + 0.5), 4294967040.0));
    wake_low = continuation_counters_words[11].load() + add_low;
    uint carry = wake_low < continuation_counters_words[11].load() ? 1u : 0u;
    wake_high = continuation_counters_words[12].load() + add_high + carry;
}}

bool inx_continuation_suspend(
    uint particle_index,
    uint particle_generation,
    uint lane_index,
    uint resume_program_counter,
    uint wake_frame,
    uint wake_time_low,
    uint wake_time_high,
    uint flags,
    uint join_index,
    uint join_expected_mask,
    uint existing_record
) {{
    inx_last_continuation_record_index = existing_record;
    if (particle_index >= continuation_counters_words[17].load()
        || lane_index >= continuation_counters_words[14].load()) {{
        continuation_counters_words[4].add(1u);
        return false;
    }}
    uint lane_slot = particle_index * continuation_counters_words[14].load() + lane_index;
    bool uses_lane_slot = inx_continuation_context_kind == 0u;
    uint record_index = existing_record;
    bool reusing_record = record_index != INX_CONTINUATION_INVALID_INDEX;
    if (record_index == INX_CONTINUATION_INVALID_INDEX) {{
        if (uses_lane_slot) {{
            uint pending_slot = continuation_lane_slots[lane_slot].add(0u);
            if (pending_slot != 0u) {{
                inx_last_continuation_record_index = pending_slot - 1u;
                return true;
            }}
        }}
        record_index = inx_continuation_pop_free();
        if (record_index == INX_CONTINUATION_INVALID_INDEX) {{
            continuation_counters_words[4].add(1u);
            return false;
        }}
        if (uses_lane_slot) {{
            uint previous = continuation_lane_slots[lane_slot].compareExchange(0u, record_index + 1u);
            if (previous != 0u) {{
                inx_continuation_push_free(record_index);
                return true;
            }}
        }}
    }} else if (uses_lane_slot
        && continuation_lane_slots[lane_slot].add(0u) != record_index + 1u) {{
        continuation_counters_words[5].add(1u);
        return false;
    }}
    uint branch_token = 0u;
    if (join_index != INX_CONTINUATION_INVALID_INDEX) {{
        branch_token = inx_continuation_join_begin(
            particle_index, particle_generation, join_index, join_expected_mask
        );
        if (branch_token == 0u) {{
            if (!reusing_record && uses_lane_slot) {{
                continuation_lane_slots[lane_slot].compareExchange(record_index + 1u, 0u);
            }}
            if (!reusing_record) inx_continuation_push_free(record_index);
            continuation_counters_words[4].add(1u);
            return false;
        }}
    }}
    uint base = inx_continuation_record_base(record_index);
    continuation_record_words[base + 0u].store(particle_index);
    continuation_record_words[base + 1u].store(particle_generation);
    continuation_record_words[base + 2u].store(continuation_counters_words[8].load());
    continuation_record_words[base + 3u].store(resume_program_counter);
    continuation_record_words[base + 4u].store(wake_frame);
    continuation_record_words[base + 5u].store(wake_time_low);
    continuation_record_words[base + 6u].store(wake_time_high);
    continuation_record_words[base + 7u].store(lane_index);
    continuation_record_words[base + 8u].store(branch_token);
    continuation_record_words[base + 9u].store(join_index);
    continuation_record_words[base + 10u].store(inx_continuation_context_kind);
    continuation_record_words[base + 11u].store(flags);
    continuation_record_words[base + 12u].store(0u);
    continuation_record_words[base + 13u].store(0u);
    continuation_record_words[base + 14u].store(inx_continuation_context_lifecycle);
    continuation_record_words[base + 15u].store(inx_continuation_context_generation);
    if (!reusing_record) inx_store_continuation_context(record_index);
    inx_last_continuation_record_index = record_index;
    DeviceMemoryBarrier();
    if (!inx_continuation_append_active(record_index)) {{
        if (!reusing_record && uses_lane_slot) {{
            continuation_lane_slots[lane_slot].compareExchange(record_index + 1u, 0u);
        }}
        if (!reusing_record) inx_continuation_push_free(record_index);
        continuation_counters_words[4].add(1u);
        return false;
    }}
    return true;
}}

bool inx_suspend_frames(
    uint particle_index,
    uint particle_generation,
    uint lane_index,
    uint resume_program_counter,
    int frames,
    uint join_index,
    uint join_expected_mask,
    uint existing_record
) {{
    return inx_continuation_suspend(
        particle_index,
        particle_generation,
        lane_index,
        resume_program_counter,
        continuation_counters_words[10].load() + uint(max(frames, 0)),
        0u,
        0u,
        0u,
        join_index,
        join_expected_mask,
        existing_record
    );
}}

bool inx_suspend_seconds(
    uint particle_index,
    uint particle_generation,
    uint lane_index,
    uint resume_program_counter,
    float seconds,
    uint join_index,
    uint join_expected_mask,
    uint existing_record
) {{
    uint wake_low = 0u;
    uint wake_high = 0u;
    inx_continuation_add_seconds(seconds, wake_low, wake_high);
    return inx_continuation_suspend(
        particle_index,
        particle_generation,
        lane_index,
        resume_program_counter,
        0u,
        wake_low,
        wake_high,
        INX_CONTINUATION_FLAG_SECONDS,
        join_index,
        join_expected_mask,
        existing_record
    );
}}

bool inx_until_frames(
    uint particle_index,
    uint particle_generation,
    uint lane_index,
    uint resume_program_counter,
    int frames,
    uint join_index,
    uint join_expected_mask,
    uint existing_record
) {{
    uint duration = uint(max(frames, 0));
    if (existing_record == INX_CONTINUATION_INVALID_INDEX && duration == 0u) {{
        return false;
    }}
    uint deadline = continuation_counters_words[10].load() + duration;
    if (existing_record != INX_CONTINUATION_INVALID_INDEX) {{
        uint existing_base = inx_continuation_record_base(existing_record);
        deadline = continuation_record_words[existing_base + 12u].load();
        if (int(continuation_counters_words[10].load() - deadline) >= 0) {{
            return false;
        }}
    }}
    bool suspended = inx_continuation_suspend(
        particle_index,
        particle_generation,
        lane_index,
        resume_program_counter,
        continuation_counters_words[10].load() + 1u,
        0u,
        0u,
        INX_CONTINUATION_FLAG_UNTIL_FRAMES,
        join_index,
        join_expected_mask,
        existing_record
    );
    if (suspended) {{
        uint record_index = inx_last_continuation_record_index;
        if (record_index != INX_CONTINUATION_INVALID_INDEX) {{
            uint base = inx_continuation_record_base(record_index);
            continuation_record_words[base + 12u].store(deadline);
        }}
    }}
    return suspended;
}}

bool inx_until_seconds(
    uint particle_index,
    uint particle_generation,
    uint lane_index,
    uint resume_program_counter,
    float seconds,
    uint join_index,
    uint join_expected_mask,
    uint existing_record
) {{
    float duration = max(seconds, 0.0);
    if (existing_record == INX_CONTINUATION_INVALID_INDEX && duration <= 0.0) {{
        return false;
    }}
    uint deadline_low = 0u;
    uint deadline_high = 0u;
    inx_continuation_add_seconds(duration, deadline_low, deadline_high);
    if (existing_record != INX_CONTINUATION_INVALID_INDEX) {{
        uint existing_base = inx_continuation_record_base(existing_record);
        deadline_low = continuation_record_words[existing_base + 12u].load();
        deadline_high = continuation_record_words[existing_base + 13u].load();
        bool reached = continuation_counters_words[12].load() > deadline_high
            || (continuation_counters_words[12].load() == deadline_high
                && continuation_counters_words[11].load() >= deadline_low);
        if (reached) return false;
    }}
    bool suspended = inx_continuation_suspend(
        particle_index,
        particle_generation,
        lane_index,
        resume_program_counter,
        continuation_counters_words[10].load() + 1u,
        0u,
        0u,
        INX_CONTINUATION_FLAG_UNTIL_SECONDS,
        join_index,
        join_expected_mask,
        existing_record
    );
    if (suspended) {{
        uint record_index = inx_last_continuation_record_index;
        if (record_index != INX_CONTINUATION_INVALID_INDEX) {{
            uint base = inx_continuation_record_base(record_index);
            continuation_record_words[base + 12u].store(deadline_low);
            continuation_record_words[base + 13u].store(deadline_high);
        }}
    }}
    return suspended;
}}
"""


def _continuation_scheduler_constants_slang() -> str:
    return """
struct ParticleContinuationConstants {
    uint capacity;
    uint particle_capacity;
    uint lane_count;
    uint join_count;
    uint program_generation;
    uint simulation_step;
    uint reset_serial;
    uint reset_requested;
    uint elapsed_time_low;
    uint elapsed_time_high;
    uint record_stride_words;
    uint system_seed;
    float delta_time;
    uint reserved0;
    uint reserved1;
    uint reserved2;
 };
INX_ROOT_CONSTANTS ConstantBuffer<ParticleContinuationConstants> continuation_pc;
"""


def _continuation_prepare_slang() -> str:
    return (
        _COMPUTE_COMMON
        + """

"""
        + _continuation_bindings_slang(0)
        + _continuation_scheduler_constants_slang()
        + """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint index = inx_continuation_linear_index();
    if (continuation_pc.reset_requested != 0u) {
        if (index < continuation_pc.capacity) {
            continuation_free_records[index].store(index);
        }
        uint lane_slot_count = continuation_pc.particle_capacity * continuation_pc.lane_count;
        if (index < lane_slot_count) continuation_lane_slots[index].store(0u);
        uint join_state_count = continuation_pc.particle_capacity * continuation_pc.join_count;
        if (index < join_state_count) continuation_join_states[index].store(uint4(0u));
    }
    if (index != 0u) return;

    uint active_count = 0u;
    if (continuation_pc.reset_requested != 0u) {
        continuation_counters_words[0].store(continuation_pc.capacity);
        continuation_counters_words[1].store(0u);
        continuation_counters_words[2].store(0u);
        continuation_counters_words[3].store(0u);
        continuation_counters_words[4].store(0u);
        continuation_counters_words[5].store(0u);
        continuation_counters_words[6].store(0u);
        continuation_counters_words[7].store(0u);
        continuation_counters_words[18].store(1u);
    } else {
        bool read_a = (continuation_pc.simulation_step & 1u) == 0u;
        active_count = read_a
            ? continuation_counters_words[1].load()
            : continuation_counters_words[2].load();
        if (read_a) continuation_counters_words[2].store(0u);
        else continuation_counters_words[1].store(0u);
        continuation_counters_words[3].store(0u);
    }
    continuation_counters_words[8].store(continuation_pc.program_generation);
    continuation_counters_words[9].store(continuation_pc.reset_serial);
    continuation_counters_words[10].store(continuation_pc.simulation_step);
    continuation_counters_words[11].store(continuation_pc.elapsed_time_low);
    continuation_counters_words[12].store(continuation_pc.elapsed_time_high);
    continuation_counters_words[13].store(continuation_pc.record_stride_words);
    continuation_counters_words[14].store(continuation_pc.lane_count);
    continuation_counters_words[15].store(continuation_pc.join_count);
    continuation_counters_words[16].store(continuation_pc.capacity);
    continuation_counters_words[17].store(continuation_pc.particle_capacity);

    uint group_count = (active_count + 255u) / 256u;
    uint group_x = min(group_count, 65535u);
    uint group_y = group_count == 0u ? 1u : (group_count + group_x - 1u) / group_x;
    ParticleContinuationClassifyIndirect_words[0].store(group_x);
    ParticleContinuationClassifyIndirect_words[1].store(group_y);
    ParticleContinuationClassifyIndirect_words[2].store(1u);
    ParticleContinuationClassifyIndirect_words[3].store(0u);
    ParticleContinuationDispatchIndirect_words[0].store(group_x);
    ParticleContinuationDispatchIndirect_words[1].store(group_y);
    ParticleContinuationDispatchIndirect_words[2].store(1u);
    ParticleContinuationDispatchIndirect_words[3].store(0u);
}
"""
    )


def _continuation_classify_slang() -> str:
    return (
        _COMPUTE_COMMON
        + """

"""
        + _continuation_bindings_slang(0)
        + _continuation_scheduler_constants_slang()
        + """
bool inx_continuation_time_reached(uint wake_low, uint wake_high) {
    return continuation_pc.elapsed_time_high > wake_high
        || (continuation_pc.elapsed_time_high == wake_high
            && continuation_pc.elapsed_time_low >= wake_low);
}

void inx_continuation_discard(uint record_index, uint base) {
    uint particle_index = continuation_record_words[base + 0u].load();
    uint lane_index = continuation_record_words[base + 7u].load();
    bool uses_lane_slot = continuation_record_words[base + 10u].load() == 0u;
    if (uses_lane_slot
        && particle_index < continuation_pc.particle_capacity
        && lane_index < continuation_pc.lane_count) {
        uint lane_slot = particle_index * continuation_pc.lane_count + lane_index;
        continuation_lane_slots[lane_slot].compareExchange(record_index + 1u, 0u);
    }
    inx_continuation_push_free(record_index);
}

[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint queue_index = inx_continuation_linear_index();
    bool read_a = (continuation_pc.simulation_step & 1u) == 0u;
    uint active_count = read_a
        ? continuation_counters_words[1].load()
        : continuation_counters_words[2].load();
    if (queue_index >= active_count) return;
    uint record_index = read_a
        ? continuation_active_records_a[queue_index].load()
        : continuation_active_records_b[queue_index].load();
    if (record_index >= continuation_pc.capacity) {
        continuation_counters_words[5].add(1u);
        return;
    }
    uint base = inx_continuation_record_base(record_index);
    if (continuation_record_words[base + 2u].load() != continuation_pc.program_generation) {
        continuation_counters_words[5].add(1u);
        inx_continuation_discard(record_index, base);
        return;
    }
    uint flags = continuation_record_words[base + 11u].load();
    bool ready = (flags & INX_CONTINUATION_FLAG_SECONDS) != 0u
        ? inx_continuation_time_reached(
            continuation_record_words[base + 5u].load(),
            continuation_record_words[base + 6u].load()
          )
        : int(continuation_pc.simulation_step - continuation_record_words[base + 4u].load()) >= 0;
    if (!ready) {
        if (!inx_continuation_append_active(record_index)) {
            continuation_counters_words[4].add(1u);
            inx_continuation_discard(record_index, base);
        }
        return;
    }
    uint destination = continuation_counters_words[3].add(1u);
    if (destination < continuation_pc.capacity) {
        continuation_ready_records[destination].store(record_index);
    } else {
        continuation_counters_words[3].add(0xffffffffu);
        continuation_counters_words[4].add(1u);
        inx_continuation_discard(record_index, base);
    }
}
"""
    )
