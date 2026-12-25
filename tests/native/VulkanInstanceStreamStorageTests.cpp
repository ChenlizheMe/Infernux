#include <function/renderer/vk/runtime/InstanceStreamStorage.h>

#include <algorithm>
#include <vector>

namespace
{
struct TestBuffer
{
    std::vector<uint8_t> bytes;
    bool failMap;
    void *Map() { return failMap ? nullptr : bytes.data(); }
};

void Check(bool condition)
{
    if (!condition)
        throw std::logic_error("instance stream transaction assertion failed");
}

void CheckGrowth(int failure)
{
    using Storage = infernux::vk::InstanceStreamStorage<TestBuffer>;
    Storage storage;
    Storage::Streams bound, retired;
    const Storage::Counts strides{16, 4, 16, 8};
    int step = 0;
    int failAt = -1;
    int publications = 0;
    auto allocate = [&](size_t bytes) -> std::shared_ptr<TestBuffer> {
        if (step++ == failAt)
            return {};
        const bool failMap = step++ == failAt;
        return std::make_shared<TestBuffer>(TestBuffer{std::vector<uint8_t>(bytes), failMap});
    };
    auto publish = [&](const Storage::Streams &old, const Storage::Streams &next) {
        if (step++ == failAt)
            throw std::runtime_error("descriptor allocation failed");
        retired = old;
        bound = next;
        ++publications;
    };

    storage.Require({2, 2, 2, 2}, strides, {}, allocate, publish);
    for (const auto &stream : bound)
        std::fill(stream.buffer->bytes.begin(), stream.buffer->bytes.end(), uint8_t{91});
    step = 0;
    failAt = failure;
    try {
        storage.Require({3, 3, 3, 3}, strides, {2, 2, 2, 2}, allocate, publish);
        Check(false);
    } catch (const std::runtime_error &) {
    }
    Check(publications == 1);
    for (size_t i = 0; i < bound.size(); ++i) {
        const auto &stream = storage[static_cast<Storage::Binding>(i)];
        Check(stream.capacity == 2 && stream.buffer == bound[i].buffer && stream.mapped == bound[i].mapped);
        Check(std::all_of(stream.buffer->bytes.begin(), stream.buffer->bytes.end(), [](auto b) { return b == 91; }));
    }

    failAt = -1;
    storage.Require({3, 3, 3, 3}, strides, {2, 2, 2, 2}, allocate, publish);
    Check(publications == 2);
    for (size_t i = 0; i < bound.size(); ++i) {
        const auto &stream = storage[static_cast<Storage::Binding>(i)];
        Check(stream.capacity == 4 && stream.buffer == bound[i].buffer && stream.buffer != retired[i].buffer);
        Check(std::equal(retired[i].buffer->bytes.begin(), retired[i].buffer->bytes.end(), stream.buffer->bytes.begin()));
    }
    step = 0;
    storage.Require({0, 1, 4, 3}, strides, {}, allocate, publish);
    Check(step == 0 && publications == 2);

    const auto verifyPrefix = [&](const Storage::Counts &live, size_t required) {
        for (auto &stream : bound)
            std::fill(stream.buffer->bytes.begin(), stream.buffer->bytes.end(), uint8_t{63});
        storage.Require({required, required, required, required}, strides, live, allocate, publish);
        for (size_t i = 0; i < bound.size(); ++i) {
            const auto &bytes = bound[i].buffer->bytes;
            const auto middle = bytes.begin() + live[i] * strides[i];
            Check(std::all_of(bytes.begin(), middle, [](auto b) { return b == 63; }));
            Check(std::all_of(middle, bytes.end(), [](auto b) { return b == 0; }));
            Check(retired[i].buffer->bytes.back() == 63);
        }
    };
    verifyPrefix({1, 1, 3, 1}, 5); // A second view, with a separate bone cursor.
    verifyPrefix({}, 9);            // Preallocate a fresh frame slot.
}
} // namespace

int main()
{
    // Each of four allocation/map boundaries followed by the one descriptor publication.
    for (int failure = 0; failure <= 8; ++failure)
        CheckGrowth(failure);
}
