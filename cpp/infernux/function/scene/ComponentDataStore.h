#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux
{

/// SoA data store for Python InxComponent numeric fields.
///
/// Schemas (class IDs and field layouts) are shared process-wide, while live
/// slot storage is sharded into per-RuntimeWorld Arenas encoded in the upper
/// 14 bits of SlotHandle::index (`(arenaId << 18) | localSlot`). This gives
/// up to 16,382 concurrent RuntimeWorlds with up to 262,143 slots per class
/// per world and zero cross-world contention during multi-world stepping.
class ComponentDataStore
{
  public:
    using SchemaTransactionId = uint64_t;
    using PreparedClassId = uint32_t;
    using SchemaCommitMap = std::unordered_map<PreparedClassId, uint32_t>;

    static constexpr PreparedClassId InvalidPreparedClassId = UINT32_MAX;
    static constexpr uint32_t kArenaShift = 18;
    static constexpr uint32_t kSlotIndexMask = (1u << kArenaShift) - 1u;
    static constexpr uint32_t kMaxArenas = (UINT32_MAX >> kArenaShift) - 1u;

    struct SlotHandle
    {
        uint32_t index = UINT32_MAX;
        uint32_t generation = 0;

        [[nodiscard]] bool IsValid() const noexcept
        {
            return index != UINT32_MAX && generation != 0;
        }
    };

    enum class DataType : uint8_t
    {
        Float64 = 0,   // explicit inx.float64 -> double
        Int64 = 1,     // explicit inx.int64   -> int64_t
        Bool = 2,      // Python bool          -> uint8_t
        Vec2 = 3,      // Vector2              -> 2 × float
        Vec3 = 4,      // Vector3              -> 3 × float
        Vec4 = 5,      // vec4f / Quat / Color -> 4 × float
        Float32 = 6,   // Unity-default float  -> float (IEEE-754 binary32)
        Int32 = 7,     // Unity-default int    -> int32_t
        UInt32 = 8,    // inx.uint32           -> uint32_t
        UInt64 = 9,    // inx.uint64           -> uint64_t
        Float16 = 10,  // inx.float16          -> uint16_t (IEEE-754 binary16)
        BFloat16 = 11, // inx.bfloat16         -> uint16_t (bfloat16)
        Int16 = 12,    // inx.int16            -> int16_t
        UInt16 = 13,   // inx.uint16           -> uint16_t
        Int8 = 14,     // inx.int8             -> int8_t
        UInt8 = 15,    // inx.uint8            -> uint8_t
        Mat4 = 16,     // Matrix4x4            -> 16 × float
    };

    [[nodiscard]] static float SafeDoubleToFloat32(double value) noexcept;
    [[nodiscard]] static uint16_t Float32ToFloat16Bits(float value) noexcept;
    [[nodiscard]] static float Float16BitsToFloat32(uint16_t bits) noexcept;
    [[nodiscard]] static uint16_t Float32ToBFloat16Bits(float value) noexcept;
    [[nodiscard]] static float BFloat16BitsToFloat32(uint16_t bits) noexcept;

    struct FieldMigration
    {
        uint32_t sourceFieldId = UINT32_MAX;
        uint32_t destinationFieldId = UINT32_MAX;
    };

    struct FieldRangeConstraint
    {
        bool active = false;
        double lo = 0.0;
        double hi = 0.0;
    };

    struct ArenaClassSnapshot
    {
        uint32_t classId = 0;
        size_t slotCount = 0;
        size_t aliveCount = 0;
        std::vector<uint8_t> alive;
        std::vector<uint32_t> generations;
        struct FieldBlob
        {
            DataType type{};
            size_t elementSize = 0;
            std::vector<uint8_t> bytes;
        };
        std::vector<FieldBlob> fields;
    };

    struct ArenaSnapshot
    {
        uint64_t nextSlotGeneration = 1;
        std::vector<ArenaClassSnapshot> classes;
    };

    static ComponentDataStore &Instance();

    // per-world arena lifecycle
    [[nodiscard]] uint32_t AcquireArena();
    void ReleaseArena(uint32_t arenaId) noexcept;
    [[nodiscard]] static uint32_t ActiveArenaId() noexcept;
    static void SetThreadArenaId(uint32_t arenaId) noexcept;
    static void SetFallbackArenaResolver(uint32_t (*resolver)() noexcept) noexcept;
    [[nodiscard]] ArenaSnapshot CaptureArenaSnapshot(uint32_t arenaId) const;
    void ValidateArenaSnapshot(uint32_t arenaId, const ArenaSnapshot &snapshot) const;
    void RestoreArenaSnapshot(uint32_t arenaId, const ArenaSnapshot &snapshot);

    // ── class / field registration ──

    uint32_t RegisterClass(const std::string &className);
    void RetireClass(uint32_t classId);
    uint32_t RegisterField(uint32_t classId, const std::string &fieldName, DataType type);
    uint32_t RegisterFixedListField(uint32_t classId, const std::string &fieldName, DataType elementType,
                                    uint32_t fixedLength);
    void RegisterFieldRange(uint32_t classId, uint32_t fieldId, double lo, double hi);
    [[nodiscard]] FieldRangeConstraint GetFieldRange(uint32_t classId, uint32_t fieldId) const;
    [[nodiscard]] uint32_t GetFieldFixedLength(uint32_t classId, uint32_t fieldId) const;
    [[nodiscard]] size_t GetFieldElementByteSize(uint32_t classId, uint32_t fieldId) const;
    using GpuMirrorSyncCallback = std::function<void(uint32_t classId, uint32_t fieldId, uint32_t arenaId)>;

    [[nodiscard]] size_t GetArenaSlotCount(uint32_t classId, uint32_t arenaId = UINT32_MAX) const;
    void ExportArenaColumnSlice(uint32_t classId, uint32_t fieldId, uint32_t arenaId, uint32_t startSlot,
                                uint32_t slotCount, void *dstBytes) const;
    void ImportArenaColumnSlice(uint32_t classId, uint32_t fieldId, uint32_t arenaId, uint32_t startSlot,
                                uint32_t slotCount, const void *srcBytes, bool markDirtyTiles = false);
    void MarkArenaColumnGpuAuthoritative(uint32_t classId, uint32_t fieldId, uint32_t arenaId = UINT32_MAX);
    void SetGpuMirrorSyncCallback(GpuMirrorSyncCallback callback);
    void ValidateSlotHandles(uint32_t classId, const SlotHandle *handles, size_t count) const;
    [[nodiscard]] std::vector<uint64_t> ConsumeDirtyTiles(uint32_t classId, uint32_t fieldId,
                                                          uint32_t arenaId = UINT32_MAX);
    [[nodiscard]] std::vector<uint64_t> GetDirtyTiles(uint32_t classId, uint32_t fieldId,
                                                      uint32_t arenaId = UINT32_MAX) const;
    uint32_t GetClassId(const std::string &className) const;
    uint32_t GetFieldId(uint32_t classId, const std::string &fieldName) const;
    [[nodiscard]] size_t GetPublishedClassCount() const noexcept;

    // -- transactional schema publication --

    SchemaTransactionId BeginSchemaTransaction();
    // A published name may be prepared again. The candidate has independent
    // storage; commit replaces name lookup, while old slots survive retirement.
    PreparedClassId PrepareClass(SchemaTransactionId transactionId, const std::string &className);
    uint32_t PrepareField(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                          const std::string &fieldName, DataType type);
    [[nodiscard]] bool HasPreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId) const;
    [[nodiscard]] PreparedClassId FindPreparedClass(SchemaTransactionId transactionId,
                                                    const std::string &className) const;
    [[nodiscard]] uint32_t GetPreparedFieldId(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                              const std::string &fieldName) const;
    bool DiscardPreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId);

    void ReservePreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId, size_t capacity);
    SlotHandle AllocatePreparedSlot(SchemaTransactionId transactionId, PreparedClassId preparedClassId);
    void ReleasePreparedSlot(SchemaTransactionId transactionId, PreparedClassId preparedClassId, SlotHandle handle);
    [[nodiscard]] bool IsPreparedSlotAlive(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                           SlotHandle handle) const;

    SlotHandle MigrateSlotToPrepared(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                     uint32_t sourceClassId, SlotHandle sourceHandle,
                                     const FieldMigration *fieldMigrations, size_t migrationCount);

    double GetPreparedFloat(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                            SlotHandle handle) const;
    void SetPreparedFloat(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                          SlotHandle handle, double value);
    int64_t GetPreparedInt(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                           SlotHandle handle) const;
    void SetPreparedInt(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                        SlotHandle handle, int64_t value);
    bool GetPreparedBool(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle) const;
    void SetPreparedBool(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, bool value);
    void GetPreparedVec2(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, float out[2]) const;
    void SetPreparedVec2(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, const float in[2]);
    void GetPreparedVec3(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, float out[3]) const;
    void SetPreparedVec3(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, const float in[3]);
    void GetPreparedVec4(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, float out[4]) const;
    void SetPreparedVec4(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, const float in[4]);
    float GetPreparedFloat32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                             SlotHandle handle) const;
    void SetPreparedFloat32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                            SlotHandle handle, float value);
    int32_t GetPreparedInt32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                             SlotHandle handle) const;
    void SetPreparedInt32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                          SlotHandle handle, int32_t value);
    uint32_t GetPreparedUInt32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                               SlotHandle handle) const;
    void SetPreparedUInt32(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                           SlotHandle handle, uint32_t value);
    uint64_t GetPreparedUInt64(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                               SlotHandle handle) const;
    void SetPreparedUInt64(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                           SlotHandle handle, uint64_t value);
    uint16_t GetPreparedFloat16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                                SlotHandle handle) const;
    void SetPreparedFloat16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                            SlotHandle handle, uint16_t bits);
    uint16_t GetPreparedBFloat16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                                 SlotHandle handle) const;
    void SetPreparedBFloat16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                             SlotHandle handle, uint16_t bits);
    int16_t GetPreparedInt16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                             SlotHandle handle) const;
    void SetPreparedInt16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                          SlotHandle handle, int16_t value);
    uint16_t GetPreparedUInt16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                               SlotHandle handle) const;
    void SetPreparedUInt16(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                           SlotHandle handle, uint16_t value);
    int8_t GetPreparedInt8(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                           SlotHandle handle) const;
    void SetPreparedInt8(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, int8_t value);
    uint8_t GetPreparedUInt8(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                             SlotHandle handle) const;
    void SetPreparedUInt8(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                          SlotHandle handle, uint8_t value);
    void GetPreparedMat4(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, float out[16]) const;
    void SetPreparedMat4(SchemaTransactionId transactionId, PreparedClassId preparedClassId, uint32_t fieldId,
                         SlotHandle handle, const float in[16]);

    SchemaCommitMap SealSchemaTransaction(SchemaTransactionId transactionId);
    [[nodiscard]] uint32_t GetPreparedFinalClassId(SchemaTransactionId transactionId,
                                                   PreparedClassId preparedClassId) const;
    SchemaCommitMap CommitSchemaTransaction(SchemaTransactionId transactionId);
    bool FinalizeSchemaTransaction(SchemaTransactionId transactionId);
    bool RollbackSchemaTransaction(SchemaTransactionId transactionId) noexcept;
    [[nodiscard]] bool IsSchemaTransactionActive(SchemaTransactionId transactionId) const noexcept;

    // ── slot lifecycle ──

    SlotHandle AllocateSlot(uint32_t classId);
    void ReleaseSlot(uint32_t classId, SlotHandle handle);
    void ReserveClass(uint32_t classId, size_t capacity);
    [[nodiscard]] size_t GetClassCapacity(uint32_t classId) const;
    [[nodiscard]] size_t GetClassAliveCount(uint32_t classId) const;
    [[nodiscard]] bool IsAlive(uint32_t classId, SlotHandle handle) const;

    // ── per-element scalar access ──

    double GetFloat(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetFloat(uint32_t classId, uint32_t fieldId, SlotHandle handle, double value);

    int64_t GetInt(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetInt(uint32_t classId, uint32_t fieldId, SlotHandle handle, int64_t value);

    bool GetBool(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetBool(uint32_t classId, uint32_t fieldId, SlotHandle handle, bool value);

    // ── per-element vector access ──

    void GetVec2(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[2]) const;
    void SetVec2(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[2]);

    void GetVec3(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[3]) const;
    void SetVec3(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[3]);

    void GetVec4(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[4]) const;
    void SetVec4(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[4]);

    float GetFloat32(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetFloat32(uint32_t classId, uint32_t fieldId, SlotHandle handle, float value);

    int32_t GetInt32(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetInt32(uint32_t classId, uint32_t fieldId, SlotHandle handle, int32_t value);

    uint32_t GetUInt32(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetUInt32(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint32_t value);

    uint64_t GetUInt64(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetUInt64(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint64_t value);

    uint16_t GetFloat16(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetFloat16(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint16_t bits);

    uint16_t GetBFloat16(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetBFloat16(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint16_t bits);

    int16_t GetInt16(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetInt16(uint32_t classId, uint32_t fieldId, SlotHandle handle, int16_t value);

    uint16_t GetUInt16(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetUInt16(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint16_t value);

    int8_t GetInt8(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetInt8(uint32_t classId, uint32_t fieldId, SlotHandle handle, int8_t value);

    uint8_t GetUInt8(uint32_t classId, uint32_t fieldId, SlotHandle handle) const;
    void SetUInt8(uint32_t classId, uint32_t fieldId, SlotHandle handle, uint8_t value);

    void GetMat4(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[16]) const;
    void SetMat4(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[16]);

    // ── batch gather/scatter ──

    void GatherFloat(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, double *out) const;
    void ScatterFloat(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const double *in);

    void GatherInt(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, int64_t *out) const;
    void ScatterInt(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const int64_t *in);

    void GatherBool(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, uint8_t *out) const;
    void ScatterBool(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const uint8_t *in);

    void GatherVec3(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, float *out) const;
    void ScatterVec3(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const float *in);

    void GatherVec2(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, float *out) const;
    void ScatterVec2(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const float *in);

    void GatherVec4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, float *out) const;
    void ScatterVec4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const float *in);

    void GatherFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, float *out) const;
    void ScatterFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const float *in);

    void GatherInt32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, int32_t *out) const;
    void ScatterInt32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const int32_t *in);

    void GatherUInt32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, uint32_t *out) const;
    void ScatterUInt32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const uint32_t *in);

    void GatherUInt64(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, uint64_t *out) const;
    void ScatterUInt64(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const uint64_t *in);

    void GatherFloat16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                       uint16_t *out) const;
    void ScatterFloat16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                        const uint16_t *in);

    void GatherBFloat16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                        uint16_t *out) const;
    void ScatterBFloat16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                         const uint16_t *in);

    void GatherInt16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, int16_t *out) const;
    void ScatterInt16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const int16_t *in);

    void GatherUInt16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, uint16_t *out) const;
    void ScatterUInt16(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const uint16_t *in);

    void GatherInt8(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, int8_t *out) const;
    void ScatterInt8(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const int8_t *in);

    void GatherUInt8(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, uint8_t *out) const;
    void ScatterUInt8(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const uint8_t *in);

    void GatherMat4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, float *out) const;
    void ScatterMat4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, const float *in);

    void GatherFixedListFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                                float *out) const;
    void ScatterFixedListFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                                 const float *in);
    void ScatterFloat32Clamped(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                               const float *in, float lo, float hi);
    void ScatterInt32Clamped(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                             const int32_t *in, int32_t lo, int32_t hi);

    /// Reset everything (e.g. scene unload).
    void Clear();

  private:
    ComponentDataStore();

    static size_t ElementSize(DataType type);
    [[nodiscard]] static constexpr uint32_t UnpackArena(SlotHandle handle) noexcept
    {
        return handle.index >> kArenaShift;
    }
    [[nodiscard]] static constexpr uint32_t UnpackSlot(SlotHandle handle) noexcept
    {
        return handle.index & kSlotIndexMask;
    }
    [[nodiscard]] static constexpr SlotHandle PackHandle(uint32_t arenaId, uint32_t localSlot,
                                                         uint32_t generation) noexcept
    {
        return SlotHandle{(arenaId << kArenaShift) | localSlot, generation};
    }

    struct FieldStorage
    {
        DataType type{};
        uint32_t fixedLength = 1;
        std::vector<std::max_align_t> data;
        std::vector<uint64_t> dirtyTiles;
        size_t elementSize = 0;
        mutable bool gpuAuthoritative = false;

        void Grow(size_t newCapacity);
        void ResetSlot(size_t slot);
        void MarkDirty(size_t slot) noexcept
        {
            const size_t word = slot >> 6u;
            if (word < dirtyTiles.size())
                dirtyTiles[word] |= (uint64_t{1} << (slot & 63u));
        }
        std::byte *RawBytes()
        {
            return Bytes();
        }
        const std::byte *RawBytes() const
        {
            return Bytes();
        }

        template <typename T> T &At(size_t slot)
        {
            return *reinterpret_cast<T *>(Bytes() + slot * elementSize);
        }
        template <typename T> const T &At(size_t slot) const
        {
            return *reinterpret_cast<const T *>(Bytes() + slot * elementSize);
        }
        float *FloatsAt(size_t slot)
        {
            return reinterpret_cast<float *>(Bytes() + slot * elementSize);
        }
        const float *FloatsAt(size_t slot) const
        {
            return reinterpret_cast<const float *>(Bytes() + slot * elementSize);
        }

      private:
        std::byte *Bytes();
        const std::byte *Bytes() const;
    };

    struct ClassSchema
    {
        std::vector<DataType> fieldTypes;
        std::vector<uint32_t> fieldFixedLengths;
        std::vector<FieldRangeConstraint> fieldRanges;
        std::unordered_map<std::string, uint32_t> fieldNameToId;
        bool retired = false;
    };

    struct ClassStorage
    {
        ClassStorage() = default;
        ClassStorage(const ClassStorage &) = delete;
        ClassStorage &operator=(const ClassStorage &) = delete;

        ClassStorage(ClassStorage &&other) noexcept
        {
            Swap(other);
        }

        ClassStorage &operator=(ClassStorage &&other) noexcept
        {
            if (this != &other)
                Swap(other);
            return *this;
        }

        std::vector<FieldStorage> fields;
        std::vector<uint8_t> alive;
        std::vector<uint32_t> generations;
        std::vector<uint32_t> nextFree;
        uint32_t freeHead = UINT32_MAX;
        size_t capacity = 0;
        size_t slotCount = 0;
        size_t aliveCount = 0;

        void SyncSchema(const std::vector<DataType> &fieldTypes, const std::vector<uint32_t> *fixedLengths = nullptr);
        void GrowTo(size_t newCapacity);
        void ReleaseStorage() noexcept;

      private:
        void Swap(ClassStorage &other) noexcept
        {
            fields.swap(other.fields);
            alive.swap(other.alive);
            generations.swap(other.generations);
            nextFree.swap(other.nextFree);
            std::swap(freeHead, other.freeHead);
            std::swap(capacity, other.capacity);
            std::swap(slotCount, other.slotCount);
            std::swap(aliveCount, other.aliveCount);
        }
    };

    struct Arena
    {
        std::vector<ClassStorage> classes;
        std::atomic<uint64_t> nextSlotGeneration{1};
        bool active = true;
    };

    struct PreparedClass
    {
        PreparedClass() = default;
        PreparedClass(const PreparedClass &) = delete;
        PreparedClass &operator=(const PreparedClass &) = delete;
        PreparedClass(PreparedClass &&) = default;
        PreparedClass &operator=(PreparedClass &&) = default;

        std::string name;
        ClassSchema schema;
        std::vector<ClassStorage> arenaStorages;
        bool active = true;

        ClassStorage &EnsureArena(uint32_t arenaId);
        const ClassStorage *FindArena(uint32_t arenaId) const noexcept;
    };

    struct SchemaTransaction
    {
        SchemaTransaction() = default;
        SchemaTransaction(const SchemaTransaction &) = delete;
        SchemaTransaction &operator=(const SchemaTransaction &) = delete;
        SchemaTransaction(SchemaTransaction &&) = default;
        SchemaTransaction &operator=(SchemaTransaction &&) = default;

        SchemaTransactionId id = 0;
        bool sealed = false;
        bool committed = false;
        size_t classCountBeforeCommit = 0;
        size_t committedClassCount = 0;
        std::vector<PreparedClass> classes;
        std::unordered_map<std::string, PreparedClassId> classNameToId;
        SchemaCommitMap commitMap;
        std::unordered_map<std::string, uint32_t> publishedNameMap;
        std::vector<uint32_t> retiredClassIds;
        std::vector<uint32_t> committedClassIds;
        std::vector<uint32_t> freeClassIdsBeforeCommit;
        std::unordered_map<uint32_t, ClassSchema> overwrittenSchemas;
    };

    std::vector<ClassSchema> m_schemas;
    std::unordered_map<std::string, uint32_t> m_classNameToId;
    mutable std::mutex m_arenaMutex;
    std::vector<std::unique_ptr<Arena>> m_arenas;
    std::vector<uint32_t> m_freeArenaIds;
    std::optional<SchemaTransaction> m_schemaTransaction;
    SchemaTransactionId m_nextSchemaTransactionId = 1;
    std::vector<uint32_t> m_freeClassIds;
    GpuMirrorSyncCallback m_gpuMirrorSyncCallback;

    void SyncGpuFieldIfNeeded(uint32_t arenaId, uint32_t classId, uint32_t fieldId) const;
    ClassSchema &RequireSchema(uint32_t classId);
    const ClassSchema &RequireSchema(uint32_t classId) const;
    Arena &RequireArena(uint32_t arenaId);
    const Arena &RequireArena(uint32_t arenaId) const;
    ClassStorage &RequireArenaClass(uint32_t arenaId, uint32_t classId);
    const ClassStorage &RequireArenaClass(uint32_t arenaId, uint32_t classId) const;
    FieldStorage &RequireArenaField(uint32_t arenaId, uint32_t classId, uint32_t fieldId, DataType expectedType);
    const FieldStorage &RequireArenaField(uint32_t arenaId, uint32_t classId, uint32_t fieldId,
                                          DataType expectedType) const;
    void ValidateSchemaField(uint32_t classId, uint32_t fieldId, DataType expectedType) const;
    static void RequireAlive(const ClassStorage &storage, uint32_t localSlot, uint32_t generation);
    SlotHandle AllocateSlotInStorage(Arena &arena, uint32_t arenaId, ClassStorage &storage, bool retired);
    static void ReleaseSlotInStorage(ClassStorage &storage, SlotHandle handle);
    static bool IsAliveInStorage(const ClassStorage &storage, SlotHandle handle) noexcept;
    static std::string LayoutIdentity(const std::string &className);
    void MarkSupersededLayouts(SchemaTransaction &transaction, const std::string &className);
    void ReclaimRetiredClass(uint32_t classId) noexcept;
    size_t TotalAliveAcrossArenas(uint32_t classId) const noexcept;

    SchemaTransaction &RequireSchemaTransaction(SchemaTransactionId transactionId);
    const SchemaTransaction &RequireSchemaTransaction(SchemaTransactionId transactionId) const;
    PreparedClass &RequirePreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                        bool requireMutable = false);
    const PreparedClass &RequirePreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId) const;
    FieldStorage &RequirePreparedField(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                       uint32_t arenaId, uint32_t fieldId, DataType expectedType,
                                       bool requireMutable = false);
    const FieldStorage &RequirePreparedField(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                             uint32_t arenaId, uint32_t fieldId, DataType expectedType) const;
    void RequireNoSchemaTransaction(const char *operation) const;
};

} // namespace infernux
