#include <function/scene/physics/inxphygpu/InxPhyGpuContactReadback.h>

#include <cassert>
#include <cstdint>
#include <iostream>

#ifdef NDEBUG
#error Test assertions must remain enabled
#endif

using namespace infernux::physics::inxphygpu;

int main()
{
    constexpr uint64_t recordBytes = 96;
    constexpr uint64_t available = uint64_t{InlineContactReportCapacity} * recordBytes;
    ContactReportReadbackPrefix prefix;
    assert(prefix.ByteSize(available, recordBytes) == 64 * recordBytes);
    assert(prefix.ByteSize(3 * recordBytes, recordBytes) == 3 * recordBytes);
    assert(prefix.ByteSize(0, recordBytes) == 0);
    assert(prefix.Fits(0, 0, recordBytes));
    assert(prefix.Fits(64, 64 * recordBytes, recordBytes));
    assert(!prefix.Fits(65, 64 * recordBytes, recordBytes));

    // The first larger step uses the full device report on that same step.
    // Its true count then fits all following receipts without a second copy.
    prefix.Observe(65, InlineContactReportCapacity);
    assert(prefix.ByteSize(available, recordBytes) == 128 * recordBytes);
    assert(prefix.Fits(65, prefix.ByteSize(available, recordBytes), recordBytes));
    prefix.Observe(1, InlineContactReportCapacity);
    assert(prefix.ByteSize(available, recordBytes) == 128 * recordBytes);

    // The compact counter spans every world/substep, including a world that
    // failed on a later substep. Accepted count alone cannot bound the prefix.
    constexpr uint32_t accepted = 4, rawAcrossSlices = 300;
    assert(prefix.Fits(accepted, prefix.ByteSize(available, recordBytes), recordBytes));
    assert(!prefix.Fits(rawAcrossSlices, prefix.ByteSize(available, recordBytes), recordBytes));
    prefix.Observe(rawAcrossSlices, InlineContactReportCapacity);
    assert(prefix.ByteSize(available, recordBytes) == 384 * recordBytes);

    // Dense reports exceed the compact device cache and still require the
    // existing exact full-report path. Learning never expands GPU storage.
    prefix.Observe(UINT32_MAX, InlineContactReportCapacity);
    assert(prefix.ByteSize(available, recordBytes) == available);
    assert(!prefix.Fits(InlineContactReportCapacity + 1, available, recordBytes));
    // A single slice reads its own prefix, including swept records. Growth is
    // bounded by the authoritative slice, independent of the compact buffer.
    constexpr uint32_t capacity = 5500;
    constexpr uint64_t sliceBytes = uint64_t{capacity} * recordBytes;
    ContactReportReadbackPrefix single;
    auto receipt = single.ByteSize(sliceBytes, recordBytes);
    assert(single.AcceptSingleSlice(0, capacity, receipt, recordBytes) == 0);
    assert(single.AcceptSingleSlice(64, capacity, receipt, recordBytes) == 64);
    const uint32_t denseCount = 4600;
    const auto received = single.AcceptSingleSlice(denseCount, capacity, receipt, recordBytes);
    assert(received == 64);
    assert(denseCount - received == 4536);
    receipt = single.ByteSize(sliceBytes, recordBytes);
    assert(receipt == 4672 * recordBytes);
    assert(single.AcceptSingleSlice(denseCount, capacity, receipt, recordBytes) == denseCount);
    assert(single.AcceptSingleSlice(capacity, capacity, receipt, recordBytes) == 4672);
    receipt = single.ByteSize(sliceBytes, recordBytes);
    assert(receipt == sliceBytes);
    assert(single.AcceptSingleSlice(capacity, capacity, receipt, recordBytes) == capacity);
    assert(single.AcceptSingleSlice(1, capacity, receipt, recordBytes) == 1);
    try {
        (void)single.AcceptSingleSlice(capacity + 1, capacity, receipt, recordBytes);
        assert(false);
    } catch (const std::logic_error &) {
    }

    // Rebuilt layouts start with the preceding slice counts. A merge can
    // exceed 32 bits, but can never request more than the available storage.
    ContactReportReadbackPrefix rebuilt;
    rebuilt.Seed(107 + 83, InlineContactReportCapacity);
    assert(rebuilt.ByteSize(available, recordBytes) == (190 + 256) * recordBytes);
    for (unsigned i = 0; i < 64; ++i)
        rebuilt.Observe(2, InlineContactReportCapacity);
    assert(rebuilt.ByteSize(available, recordBytes) == 64 * recordBytes);
    rebuilt.Seed(uint64_t{UINT32_MAX} + 7, InlineContactReportCapacity);
    assert(rebuilt.ByteSize(available, recordBytes) == available);

    ContactReportReadbackPrefix burst;
    burst.Seed(508, capacity);
    assert(burst.ByteSize(sliceBytes, recordBytes) == 764 * recordBytes);
    assert(burst.ByteSize(510 * recordBytes, recordBytes) == 510 * recordBytes);
    assert(burst.AcceptSingleSlice(500, capacity, 764 * recordBytes, recordBytes) == 500);
    assert(burst.ByteSize(sliceBytes, recordBytes) == 576 * recordBytes);
    burst.Seed(508, capacity);
    assert(burst.AcceptSingleSlice(803, capacity, 764 * recordBytes, recordBytes) == 764);
    assert(burst.ByteSize(sliceBytes, recordBytes) == 896 * recordBytes);

    // A topology edit can turn a thin contact set into a dense one before
    // the next step, even when it just replaced existing actors.
    ContactReportReadbackPrefix edits;
    edits.Seed(57, capacity);
    receipt = edits.ByteSize(sliceBytes, recordBytes);
    assert(edits.AcceptSingleSlice(249, capacity, receipt, recordBytes) == 249);
    for (const auto count : {256u, 265u, 246u, 260u}) {
        receipt = edits.ByteSize(sliceBytes, recordBytes);
        assert(receipt < 512 * recordBytes);
        assert(edits.AcceptSingleSlice(count, capacity, receipt, recordBytes) == count);
    }
    // Keep the largest requested receipt from the whole shrink window.
    edits.Observe(122, capacity);
    for (unsigned i = 0; i < 31; ++i)
        edits.Observe(4, capacity);
    assert(edits.ByteSize(sliceBytes, recordBytes) == 192 * recordBytes);

    ContactReportReadbackPrefix growth;
    growth.Seed(0, capacity, 48);
    assert(growth.ByteSize(sliceBytes, recordBytes) == 192 * recordBytes);
    growth.Observe(8, capacity);
    assert(growth.ByteSize(sliceBytes, recordBytes) == 64 * recordBytes);
    growth.Seed(50, capacity, UINT64_MAX);
    assert(growth.ByteSize(sliceBytes, recordBytes) == 306 * recordBytes);
    assert(growth.AcceptSingleSlice(333, capacity, 306 * recordBytes, recordBytes) == 306);
    assert(growth.ByteSize(sliceBytes, recordBytes) == 448 * recordBytes);

    ContactReportReadbackPrefix large;
    assert(large.AcceptSingleSlice(UINT32_MAX, UINT32_MAX, 64 * recordBytes, recordBytes) == 64);
    const auto maxBytes = uint64_t{UINT32_MAX} * recordBytes;
    assert(large.ByteSize(maxBytes, recordBytes) == maxBytes);
    std::cout << "Adaptive contact readback prefix tests passed\n";
}
