#include "Guid.h"

#include <array>
#include <cstdint>
#include <mutex>
#include <random>

namespace infernux
{
namespace
{
std::mt19937_64 &ThreadGuidGenerator()
{
    static std::mutex s_seedMutex;
    static std::mt19937_64 s_seedGenerator = [] {
        std::random_device device;
        std::array<uint32_t, 10> entropy{};
        for (auto &value : entropy)
            value = device();
        std::seed_seq seed(entropy.begin(), entropy.end());
        return std::mt19937_64(seed);
    }();
    thread_local std::mt19937_64 s_threadGenerator = [] {
        std::array<uint32_t, 8> threadSeed{};
        {
            std::lock_guard lock(s_seedMutex);
            for (size_t i = 0; i < threadSeed.size(); i += 2) {
                const uint64_t word = s_seedGenerator();
                threadSeed[i] = static_cast<uint32_t>(word);
                threadSeed[i + 1] = static_cast<uint32_t>(word >> 32u);
            }
        }
        std::seed_seq seq(threadSeed.begin(), threadSeed.end());
        return std::mt19937_64(seq);
    }();
    return s_threadGenerator;
}
} // namespace

std::string GenerateGuid()
{
    auto &generator = ThreadGuidGenerator();
    uint64_t w0 = (generator() & 0xffffffffffff0fffULL) | 0x4000ULL;
    uint64_t w1 = (generator() & 0x3fffffffffffffffULL) | 0x8000000000000000ULL;

    constexpr char digits[] = "0123456789abcdef";
    std::string result(32, '\0');
    char *out = result.data();
    for (int shift = 60; shift >= 0; shift -= 4)
        *out++ = digits[(w0 >> shift) & 0xfu];
    for (int shift = 60; shift >= 0; shift -= 4)
        *out++ = digits[(w1 >> shift) & 0xfu];
    return result;
}
} // namespace infernux
