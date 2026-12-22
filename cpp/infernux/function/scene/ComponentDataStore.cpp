#include "ComponentDataStore.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace
{
template <typename To, typename From> inline To InxBitCast(const From &src) noexcept
{
    static_assert(sizeof(To) == sizeof(From));
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}
} // namespace

namespace infernux
{

namespace
{
constexpr uint32_t kUnsetThreadArenaId = UINT32_MAX;
thread_local uint32_t t_threadArenaId = kUnsetThreadArenaId;
std::atomic<uint32_t (*)() noexcept> s_fallbackArenaResolver{nullptr};
} // namespace

ComponentDataStore &ComponentDataStore::Instance()
{
    // Intentionally leaked until EngineServices owns subsystem shutdown order.
    static ComponentDataStore *instance = new ComponentDataStore();
    return *instance;
}

ComponentDataStore::ComponentDataStore()
{
    // Arena 0 serves standalone native tests and fallback allocations.
    m_arenas.push_back(std::make_unique<Arena>());
}

uint32_t ComponentDataStore::ActiveArenaId() noexcept
{
    const uint32_t scoped = t_threadArenaId;
    if (scoped != kUnsetThreadArenaId)
        return scoped;
    if (const auto resolver = s_fallbackArenaResolver.load(std::memory_order_acquire))
        return resolver();
    return 0u;
}

void ComponentDataStore::SetThreadArenaId(uint32_t arenaId) noexcept
{
    t_threadArenaId = arenaId;
}

void ComponentDataStore::SetFallbackArenaResolver(uint32_t (*resolver)() noexcept) noexcept
{
    s_fallbackArenaResolver.store(resolver, std::memory_order_release);
}

uint32_t ComponentDataStore::AcquireArena()
{
    std::lock_guard<std::mutex> lock(m_arenaMutex);
    uint32_t id = 0;
    if (!m_freeArenaIds.empty()) {
        id = m_freeArenaIds.back();
        m_freeArenaIds.pop_back();
        auto &arena = *m_arenas[id];
        arena.classes.clear();
        arena.active = true;
    } else {
        if (m_arenas.size() > kMaxArenas)
            throw std::overflow_error("ComponentDataStore: per-world arena capacity exhausted");
        id = static_cast<uint32_t>(m_arenas.size());
        m_arenas.push_back(std::make_unique<Arena>());
    }
    return id;
}

void ComponentDataStore::ReleaseArena(uint32_t arenaId) noexcept
{
    if (arenaId == 0)
        return;
    std::lock_guard<std::mutex> lock(m_arenaMutex);
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        return;
    m_arenas[arenaId]->classes.clear();
    m_arenas[arenaId]->active = false;
    m_freeArenaIds.push_back(arenaId);
}

float ComponentDataStore::SafeDoubleToFloat32(double value) noexcept
{
    if (std::isnan(value))
        return std::numeric_limits<float>::quiet_NaN();
    if (std::isinf(value))
        return value < 0.0 ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
    if (value > kMaxF32)
        return std::numeric_limits<float>::infinity();
    if (value < -kMaxF32)
        return -std::numeric_limits<float>::infinity();
    return static_cast<float>(value);
}

uint16_t ComponentDataStore::Float32ToBFloat16Bits(float value) noexcept
{
    if (std::isnan(value))
        return 0x7FC0u;
    const uint32_t u32 = InxBitCast<uint32_t>(value);
    const uint32_t lsb = (u32 >> 16u) & 1u;
    const uint32_t rounded = u32 + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16u);
}

float ComponentDataStore::BFloat16BitsToFloat32(uint16_t bits) noexcept
{
    const uint32_t u32 = static_cast<uint32_t>(bits) << 16u;
    return InxBitCast<float>(u32);
}

uint16_t ComponentDataStore::Float32ToFloat16Bits(float value) noexcept
{
    const uint32_t f = InxBitCast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((f >> 16u) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (((f >> 23u) & 0xFFu) == 0xFFu) {
        if (mant != 0)
            return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10)
            return sign;
        mant |= 0x00800000u;
        const int32_t shift = 14 - exp;
        const uint32_t halfBit = 1u << (shift - 1);
        const uint32_t remMask = halfBit - 1u;
        uint32_t sub = mant >> shift;
        if ((mant & halfBit) != 0 && ((mant & remMask) != 0 || (sub & 1u) != 0))
            ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);

    const uint32_t lsb = (mant >> 13u) & 1u;
    const uint32_t rounded = mant + 0x0FFFu + lsb;
    if (rounded >= 0x00800000u) {
        if (exp + 1 >= 31)
            return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp + 1) << 10u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10u) | static_cast<uint16_t>(rounded >> 13u));
}

float ComponentDataStore::Float16BitsToFloat32(uint16_t bits) noexcept
{
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10u) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(bits) & 0x03FFu;

    if (exp == 0) {
        if (mant == 0)
            return InxBitCast<float>(sign);
        uint32_t e = 127 - 14;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1u;
            --e;
        }
        mant &= 0x03FFu;
        return InxBitCast<float>(sign | (e << 23u) | (mant << 13u));
    }
    if (exp == 31) {
        return InxBitCast<float>(sign | 0x7F800000u | (mant << 13u));
    }
    return InxBitCast<float>(sign | ((exp + (127 - 15)) << 23u) | (mant << 13u));
}

size_t ComponentDataStore::ElementSize(DataType type)
{
    switch (type) {
    case DataType::Float64:
        return sizeof(double);
    case DataType::Int64:
        return sizeof(int64_t);
    case DataType::Bool:
        return sizeof(uint8_t);
    case DataType::Vec2:
        return sizeof(float) * 2;
    case DataType::Vec3:
        return sizeof(float) * 3;
    case DataType::Vec4:
        return sizeof(float) * 4;
    case DataType::Float32:
        return sizeof(float);
    case DataType::Int32:
        return sizeof(int32_t);
    case DataType::UInt32:
        return sizeof(uint32_t);
    case DataType::UInt64:
        return sizeof(uint64_t);
    case DataType::Float16:
    case DataType::BFloat16:
    case DataType::UInt16:
        return sizeof(uint16_t);
    case DataType::Int16:
        return sizeof(int16_t);
    case DataType::Int8:
        return sizeof(int8_t);
    case DataType::UInt8:
        return sizeof(uint8_t);
    case DataType::Mat4:
        return sizeof(float) * 16;
    }
    throw std::invalid_argument("ComponentDataStore: invalid field data type");
}

std::byte *ComponentDataStore::FieldStorage::Bytes()
{
    return reinterpret_cast<std::byte *>(data.data());
}

const std::byte *ComponentDataStore::FieldStorage::Bytes() const
{
    return reinterpret_cast<const std::byte *>(data.data());
}

void ComponentDataStore::FieldStorage::Grow(size_t newCapacity)
{
    const size_t byteCount = newCapacity * elementSize;
    const size_t wordCount = (byteCount + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
    data.resize(wordCount);
    const size_t tileWords = (newCapacity + 63u) / 64u;
    dirtyTiles.resize(tileWords, 0ull);
}

void ComponentDataStore::FieldStorage::ResetSlot(size_t slot)
{
    std::memset(Bytes() + slot * elementSize, 0, elementSize);
    MarkDirty(slot);
}

void ComponentDataStore::ClassStorage::SyncSchema(const std::vector<DataType> &fieldTypes,
                                                  const std::vector<uint32_t> *fixedLengths)
{
    if (fields.size() == fieldTypes.size())
        return;
    const size_t prev = fields.size();
    fields.resize(fieldTypes.size());
    for (size_t i = prev; i < fieldTypes.size(); ++i) {
        const uint32_t fixedLen =
            (fixedLengths && i < fixedLengths->size() && (*fixedLengths)[i] > 0) ? (*fixedLengths)[i] : 1u;
        fields[i].type = fieldTypes[i];
        fields[i].fixedLength = fixedLen;
        fields[i].elementSize = ElementSize(fieldTypes[i]) * static_cast<size_t>(fixedLen);
        if (capacity > 0)
            fields[i].Grow(capacity);
    }
}

void ComponentDataStore::ClassStorage::ReleaseStorage() noexcept
{
    std::vector<FieldStorage>().swap(fields);
    std::vector<uint8_t>().swap(alive);
    std::vector<uint32_t>().swap(generations);
    std::vector<uint32_t>().swap(nextFree);
    freeHead = UINT32_MAX;
    capacity = 0;
    slotCount = 0;
    aliveCount = 0;
}

void ComponentDataStore::ClassStorage::GrowTo(size_t newCapacity)
{
    if (newCapacity <= capacity)
        return;
    if (newCapacity > static_cast<size_t>(kSlotIndexMask) + 1u)
        throw std::overflow_error("ComponentDataStore: per-world class slot capacity exhausted");
    for (auto &field : fields) {
        field.Grow(newCapacity);
    }
    alive.resize(newCapacity, 0);
    generations.resize(newCapacity, 1);
    nextFree.resize(newCapacity, UINT32_MAX);
    capacity = newCapacity;
}

ComponentDataStore::ClassStorage &ComponentDataStore::PreparedClass::EnsureArena(uint32_t arenaId)
{
    if (arenaId >= arenaStorages.size())
        arenaStorages.resize(static_cast<size_t>(arenaId) + 1u);
    auto &storage = arenaStorages[arenaId];
    storage.SyncSchema(schema.fieldTypes, &schema.fieldFixedLengths);
    return storage;
}

const ComponentDataStore::ClassStorage *ComponentDataStore::PreparedClass::FindArena(uint32_t arenaId) const noexcept
{
    return arenaId < arenaStorages.size() ? &arenaStorages[arenaId] : nullptr;
}

std::string ComponentDataStore::LayoutIdentity(const std::string &className)
{
    const auto separator = className.rfind('@');
    return separator == std::string::npos ? std::string{} : className.substr(0, separator);
}

void ComponentDataStore::MarkSupersededLayouts(SchemaTransaction &transaction, const std::string &className)
{
    const std::string identity = LayoutIdentity(className);
    for (const auto &[publishedName, classId] : m_classNameToId) {
        if (classId >= m_schemas.size() ||
            (publishedName != className && (identity.empty() || LayoutIdentity(publishedName) != identity)))
            continue;
        auto &schema = m_schemas[classId];
        if (schema.retired)
            continue;
        schema.retired = true;
        transaction.retiredClassIds.push_back(classId);
    }
}

size_t ComponentDataStore::TotalAliveAcrossArenas(uint32_t classId) const noexcept
{
    size_t total = 0;
    for (const auto &arena : m_arenas) {
        if (arena && arena->active && classId < arena->classes.size())
            total += arena->classes[classId].aliveCount;
    }
    return total;
}

void ComponentDataStore::ReclaimRetiredClass(uint32_t classId) noexcept
{
    if (classId >= m_schemas.size())
        return;
    auto &schema = m_schemas[classId];
    if (!schema.retired || TotalAliveAcrossArenas(classId) != 0)
        return;

    schema.fieldTypes.clear();
    schema.fieldFixedLengths.clear();
    schema.fieldRanges.clear();
    schema.fieldNameToId.clear();
    for (auto &arena : m_arenas) {
        if (arena && classId < arena->classes.size())
            arena->classes[classId].ReleaseStorage();
    }
    if (std::find(m_freeClassIds.begin(), m_freeClassIds.end(), classId) == m_freeClassIds.end())
        m_freeClassIds.push_back(classId);
}

ComponentDataStore::ClassSchema &ComponentDataStore::RequireSchema(uint32_t classId)
{
    if (classId >= m_schemas.size())
        throw std::out_of_range("ComponentDataStore: invalid class id");
    return m_schemas[classId];
}

const ComponentDataStore::ClassSchema &ComponentDataStore::RequireSchema(uint32_t classId) const
{
    if (classId >= m_schemas.size())
        throw std::out_of_range("ComponentDataStore: invalid class id");
    return m_schemas[classId];
}

ComponentDataStore::Arena &ComponentDataStore::RequireArena(uint32_t arenaId)
{
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    return *m_arenas[arenaId];
}

const ComponentDataStore::Arena &ComponentDataStore::RequireArena(uint32_t arenaId) const
{
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    return *m_arenas[arenaId];
}

ComponentDataStore::ClassStorage &ComponentDataStore::RequireArenaClass(uint32_t arenaId, uint32_t classId)
{
    const auto &schema = RequireSchema(classId);
    auto &arena = RequireArena(arenaId);
    if (classId >= arena.classes.size())
        arena.classes.resize(m_schemas.size());
    auto &storage = arena.classes[classId];
    storage.SyncSchema(schema.fieldTypes, &schema.fieldFixedLengths);
    return storage;
}

const ComponentDataStore::ClassStorage &ComponentDataStore::RequireArenaClass(uint32_t arenaId, uint32_t classId) const
{
    const auto &schema = RequireSchema(classId);
    const auto &arena = RequireArena(arenaId);
    if (classId >= arena.classes.size()) {
        static const ClassStorage empty{};
        (void)schema;
        return empty;
    }
    return arena.classes[classId];
}

void ComponentDataStore::ValidateSchemaField(uint32_t classId, uint32_t fieldId, DataType expectedType) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    if (schema.fieldTypes[fieldId] != expectedType)
        throw std::invalid_argument("ComponentDataStore: field type mismatch");
}

void ComponentDataStore::SyncGpuFieldIfNeeded(uint32_t arenaId, uint32_t classId, uint32_t fieldId) const
{
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        return;
    const auto &arena = *m_arenas[arenaId];
    if (classId >= arena.classes.size())
        return;
    const auto &storage = arena.classes[classId];
    if (fieldId >= storage.fields.size() || !storage.fields[fieldId].gpuAuthoritative)
        return;
    storage.fields[fieldId].gpuAuthoritative = false;
    if (m_gpuMirrorSyncCallback)
        m_gpuMirrorSyncCallback(classId, fieldId, arenaId);
}

ComponentDataStore::FieldStorage &ComponentDataStore::RequireArenaField(uint32_t arenaId, uint32_t classId,
                                                                        uint32_t fieldId, DataType expectedType)
{
    ValidateSchemaField(classId, fieldId, expectedType);
    auto &storage = RequireArenaClass(arenaId, classId);
    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    return storage.fields[fieldId];
}

const ComponentDataStore::FieldStorage &
ComponentDataStore::RequireArenaField(uint32_t arenaId, uint32_t classId, uint32_t fieldId, DataType expectedType) const
{
    ValidateSchemaField(classId, fieldId, expectedType);
    const auto &storage = RequireArenaClass(arenaId, classId);
    if (fieldId >= storage.fields.size())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    return storage.fields[fieldId];
}

void ComponentDataStore::RequireAlive(const ClassStorage &storage, uint32_t localSlot, uint32_t generation)
{
    if (generation == 0 || localSlot >= storage.slotCount || !storage.alive[localSlot] ||
        storage.generations[localSlot] != generation) {
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    }
}

ComponentDataStore::SlotHandle ComponentDataStore::AllocateSlotInStorage(Arena &arena, uint32_t arenaId,
                                                                         ClassStorage &storage, bool retired)
{
    if (retired)
        throw std::logic_error("ComponentDataStore: cannot allocate from a retired class layout");
    const uint64_t nextGen = arena.nextSlotGeneration.fetch_add(1, std::memory_order_relaxed);
    if (nextGen > UINT32_MAX)
        throw std::overflow_error("ComponentDataStore: slot generation space exhausted");
    uint32_t localSlot = UINT32_MAX;
    if (storage.freeHead != UINT32_MAX) {
        localSlot = storage.freeHead;
        storage.freeHead = storage.nextFree[localSlot];
    } else {
        if (storage.slotCount == storage.capacity) {
            const size_t newCapacity = storage.capacity == 0 ? 16 : storage.capacity * 2;
            storage.GrowTo(newCapacity);
        }
        if (storage.slotCount > kSlotIndexMask)
            throw std::overflow_error("ComponentDataStore: per-world slot space exhausted");
        localSlot = static_cast<uint32_t>(storage.slotCount++);
    }

    storage.generations[localSlot] = static_cast<uint32_t>(nextGen);
    storage.alive[localSlot] = 1;
    storage.nextFree[localSlot] = UINT32_MAX;
    for (auto &field : storage.fields)
        field.ResetSlot(localSlot);
    ++storage.aliveCount;
    return PackHandle(arenaId, localSlot, storage.generations[localSlot]);
}

void ComponentDataStore::ReleaseSlotInStorage(ClassStorage &storage, SlotHandle handle)
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t localSlot = UnpackSlot(handle);
    RequireAlive(storage, localSlot, handle.generation);
    storage.alive[localSlot] = 0;
    uint32_t &generation = storage.generations[localSlot];
    if (++generation == 0)
        generation = 1;
    storage.nextFree[localSlot] = storage.freeHead;
    storage.freeHead = localSlot;
    --storage.aliveCount;
}

bool ComponentDataStore::IsAliveInStorage(const ClassStorage &storage, SlotHandle handle) noexcept
{
    if (!handle.IsValid())
        return false;
    const uint32_t localSlot = UnpackSlot(handle);
    return localSlot < storage.slotCount && storage.alive[localSlot] &&
           storage.generations[localSlot] == handle.generation;
}

void ComponentDataStore::RequireNoSchemaTransaction(const char *operation) const
{
    if (m_schemaTransaction) {
        throw std::logic_error(std::string("ComponentDataStore: cannot ") + operation +
                               " while a schema transaction is active");
    }
}

uint32_t ComponentDataStore::RegisterClass(const std::string &className)
{
    RequireNoSchemaTransaction("register a class");
    if (className.empty())
        throw std::invalid_argument("ComponentDataStore: class name cannot be empty");
    const auto it = m_classNameToId.find(className);
    if (it != m_classNameToId.end())
        return it->second;

    const uint32_t id = m_freeClassIds.empty() ? static_cast<uint32_t>(m_schemas.size()) : m_freeClassIds.back();
    if (m_freeClassIds.empty()) {
        m_schemas.emplace_back();
    } else {
        m_freeClassIds.pop_back();
        m_schemas[id] = ClassSchema{};
    }
    for (auto &arena : m_arenas) {
        if (!arena || !arena->active)
            continue;
        if (id >= arena->classes.size())
            arena->classes.resize(m_schemas.size());
        else
            arena->classes[id] = ClassStorage{};
    }
    m_classNameToId.emplace(className, id);
    return id;
}

void ComponentDataStore::RetireClass(uint32_t classId)
{
    RequireNoSchemaTransaction("retire a class");
    auto &schema = RequireSchema(classId);
    schema.retired = true;
    for (auto it = m_classNameToId.begin(); it != m_classNameToId.end();) {
        if (it->second == classId)
            it = m_classNameToId.erase(it);
        else
            ++it;
    }
    ReclaimRetiredClass(classId);
}

uint32_t ComponentDataStore::RegisterField(uint32_t classId, const std::string &fieldName, DataType type)
{
    RequireNoSchemaTransaction("register a field");
    if (fieldName.empty())
        throw std::invalid_argument("ComponentDataStore: field name cannot be empty");
    (void)ElementSize(type);
    auto &schema = RequireSchema(classId);
    const auto existing = schema.fieldNameToId.find(fieldName);
    if (existing != schema.fieldNameToId.end()) {
        if (schema.fieldTypes[existing->second] != type)
            throw std::invalid_argument("ComponentDataStore: field re-registered with a different type");
        return existing->second;
    }

    const uint32_t fieldId = static_cast<uint32_t>(schema.fieldTypes.size());
    schema.fieldTypes.push_back(type);
    schema.fieldFixedLengths.push_back(1u);
    schema.fieldRanges.emplace_back();
    schema.fieldNameToId.emplace(fieldName, fieldId);
    for (auto &arena : m_arenas) {
        if (arena && arena->active && classId < arena->classes.size())
            arena->classes[classId].SyncSchema(schema.fieldTypes, &schema.fieldFixedLengths);
    }
    return fieldId;
}

uint32_t ComponentDataStore::RegisterFixedListField(uint32_t classId, const std::string &fieldName,
                                                    DataType elementType, uint32_t fixedLength)
{
    RequireNoSchemaTransaction("register a fixed-list field");
    if (fieldName.empty() || fixedLength == 0)
        throw std::invalid_argument("ComponentDataStore: fixed-list field requires non-empty name and length > 0");
    (void)ElementSize(elementType);
    auto &schema = RequireSchema(classId);
    const auto existing = schema.fieldNameToId.find(fieldName);
    if (existing != schema.fieldNameToId.end()) {
        const uint32_t fid = existing->second;
        const uint32_t curLen = fid < schema.fieldFixedLengths.size() ? schema.fieldFixedLengths[fid] : 1u;
        if (schema.fieldTypes[fid] != elementType || curLen != fixedLength)
            throw std::invalid_argument("ComponentDataStore: fixed-list field re-registered with mismatched layout");
        return fid;
    }

    const uint32_t fieldId = static_cast<uint32_t>(schema.fieldTypes.size());
    schema.fieldTypes.push_back(elementType);
    schema.fieldFixedLengths.push_back(fixedLength);
    schema.fieldRanges.emplace_back();
    schema.fieldNameToId.emplace(fieldName, fieldId);
    for (auto &arena : m_arenas) {
        if (arena && arena->active && classId < arena->classes.size())
            arena->classes[classId].SyncSchema(schema.fieldTypes, &schema.fieldFixedLengths);
    }
    return fieldId;
}

void ComponentDataStore::RegisterFieldRange(uint32_t classId, uint32_t fieldId, double lo, double hi)
{
    auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id for range constraint");
    if (lo > hi)
        std::swap(lo, hi);
    if (schema.fieldRanges.size() < schema.fieldTypes.size())
        schema.fieldRanges.resize(schema.fieldTypes.size());
    schema.fieldRanges[fieldId] = FieldRangeConstraint{true, lo, hi};
}

ComponentDataStore::FieldRangeConstraint ComponentDataStore::GetFieldRange(uint32_t classId, uint32_t fieldId) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    if (fieldId >= schema.fieldRanges.size())
        return {};
    return schema.fieldRanges[fieldId];
}

uint32_t ComponentDataStore::GetFieldFixedLength(uint32_t classId, uint32_t fieldId) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    return fieldId < schema.fieldFixedLengths.size() ? schema.fieldFixedLengths[fieldId] : 1u;
}

size_t ComponentDataStore::GetFieldElementByteSize(uint32_t classId, uint32_t fieldId) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    const uint32_t fixedLen = fieldId < schema.fieldFixedLengths.size() ? schema.fieldFixedLengths[fieldId] : 1u;
    return ElementSize(schema.fieldTypes[fieldId]) * static_cast<size_t>(fixedLen > 0 ? fixedLen : 1u);
}

size_t ComponentDataStore::GetArenaSlotCount(uint32_t classId, uint32_t arenaId) const
{
    (void)RequireSchema(classId);
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    const auto &arena = RequireArena(resolvedArena);
    if (classId >= arena.classes.size())
        return 0;
    return arena.classes[classId].slotCount;
}

void ComponentDataStore::ExportArenaColumnSlice(uint32_t classId, uint32_t fieldId, uint32_t arenaId,
                                                uint32_t startSlot, uint32_t slotCount, void *dstBytes) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    if (slotCount == 0 || !dstBytes)
        return;
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    SyncGpuFieldIfNeeded(resolvedArena, classId, fieldId);
    const auto &storage = RequireArenaClass(resolvedArena, classId);
    if (fieldId >= storage.fields.size() || startSlot >= storage.slotCount) {
        std::memset(dstBytes, 0, slotCount * GetFieldElementByteSize(classId, fieldId));
        return;
    }
    const auto &field = storage.fields[fieldId];
    const size_t avail = std::min<size_t>(slotCount, storage.slotCount - startSlot);
    std::memcpy(dstBytes, field.RawBytes() + static_cast<size_t>(startSlot) * field.elementSize,
                avail * field.elementSize);
    if (avail < slotCount) {
        std::memset(static_cast<std::byte *>(dstBytes) + avail * field.elementSize, 0,
                    (slotCount - avail) * field.elementSize);
    }
}

void ComponentDataStore::ImportArenaColumnSlice(uint32_t classId, uint32_t fieldId, uint32_t arenaId,
                                                uint32_t startSlot, uint32_t slotCount, const void *srcBytes,
                                                bool markDirtyTiles)
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    if (slotCount == 0 || !srcBytes)
        return;
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    auto &storage = RequireArenaClass(resolvedArena, classId);
    if (fieldId >= storage.fields.size() || startSlot >= storage.slotCount)
        return;
    auto &field = storage.fields[fieldId];
    field.gpuAuthoritative = false;
    const size_t avail = std::min<size_t>(slotCount, storage.slotCount - startSlot);
    std::memcpy(field.RawBytes() + static_cast<size_t>(startSlot) * field.elementSize, srcBytes,
                avail * field.elementSize);
    if (markDirtyTiles) {
        for (size_t s = startSlot; s < startSlot + avail; ++s)
            field.MarkDirty(s);
    }
}

void ComponentDataStore::MarkArenaColumnGpuAuthoritative(uint32_t classId, uint32_t fieldId, uint32_t arenaId)
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    auto &storage = RequireArenaClass(resolvedArena, classId);
    auto &field = storage.fields[fieldId];
    std::fill(field.dirtyTiles.begin(), field.dirtyTiles.end(), 0ull);
    field.gpuAuthoritative = true;
}

void ComponentDataStore::SetGpuMirrorSyncCallback(GpuMirrorSyncCallback callback)
{
    m_gpuMirrorSyncCallback = std::move(callback);
}

void ComponentDataStore::ValidateSlotHandles(uint32_t classId, const SlotHandle *handles, size_t count) const
{
    (void)RequireSchema(classId);
    if (count == 0)
        return;
    if (!handles)
        throw std::invalid_argument("ComponentDataStore: slot handles pointer is null");
    uint32_t cachedArena = UINT32_MAX;
    const ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArena) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            cachedArena = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
}

std::vector<uint64_t> ComponentDataStore::ConsumeDirtyTiles(uint32_t classId, uint32_t fieldId, uint32_t arenaId)
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    auto &storage = RequireArenaClass(resolvedArena, classId);
    auto &tiles = storage.fields[fieldId].dirtyTiles;
    std::vector<uint64_t> out = tiles;
    std::fill(tiles.begin(), tiles.end(), 0ull);
    return out;
}

std::vector<uint64_t> ComponentDataStore::GetDirtyTiles(uint32_t classId, uint32_t fieldId, uint32_t arenaId) const
{
    const auto &schema = RequireSchema(classId);
    if (fieldId >= schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid field id");
    const uint32_t resolvedArena = arenaId == UINT32_MAX ? ActiveArenaId() : arenaId;
    const auto &storage = RequireArenaClass(resolvedArena, classId);
    if (fieldId >= storage.fields.size())
        return {};
    return storage.fields[fieldId].dirtyTiles;
}

ComponentDataStore::ArenaSnapshot ComponentDataStore::CaptureArenaSnapshot(uint32_t arenaId) const
{
    const auto &arena = RequireArena(arenaId);
    ArenaSnapshot snap;
    snap.nextSlotGeneration = arena.nextSlotGeneration.load(std::memory_order_acquire);
    snap.classes.reserve(arena.classes.size());
    for (uint32_t classId = 0; classId < arena.classes.size(); ++classId) {
        const auto &src = arena.classes[classId];
        if (src.slotCount == 0 && src.capacity == 0)
            continue;
        ArenaClassSnapshot clsSnap;
        clsSnap.classId = classId;
        clsSnap.slotCount = src.slotCount;
        clsSnap.aliveCount = src.aliveCount;
        clsSnap.alive.assign(src.alive.begin(), src.alive.begin() + src.slotCount);
        clsSnap.generations.assign(src.generations.begin(), src.generations.begin() + src.slotCount);
        clsSnap.fields.resize(src.fields.size());
        for (size_t f = 0; f < src.fields.size(); ++f) {
            SyncGpuFieldIfNeeded(arenaId, classId, static_cast<uint32_t>(f));
            const auto &field = src.fields[f];
            auto &blob = clsSnap.fields[f];
            blob.type = field.type;
            blob.elementSize = field.elementSize;
            const size_t byteLen = src.slotCount * field.elementSize;
            blob.bytes.resize(byteLen);
            if (byteLen > 0)
                std::memcpy(blob.bytes.data(), field.RawBytes(), byteLen);
        }
        snap.classes.push_back(std::move(clsSnap));
    }
    return snap;
}

void ComponentDataStore::ValidateArenaSnapshot(uint32_t arenaId, const ArenaSnapshot &snapshot) const
{
    const auto &arena = RequireArena(arenaId);
    const auto require = [](bool match) {
        if (!match)
            throw std::invalid_argument("World snapshot component storage topology has changed");
    };
    auto entry = snapshot.classes.begin();
    for (uint32_t classId = 0; classId < arena.classes.size(); ++classId) {
        const auto &dst = arena.classes[classId];
        if (!dst.capacity && !dst.slotCount)
            continue;
        require(entry != snapshot.classes.end() && entry->classId == classId);
        const auto &source = *entry++;
        const auto slots = dst.slotCount;
        require(!m_schemas[classId].retired && source.slotCount == slots && source.aliveCount == dst.aliveCount &&
                source.alive.size() >= slots && source.fields.size() == dst.fields.size());
        require(std::equal(source.alive.begin(), source.alive.begin() + slots, dst.alive.begin()));
        for (size_t index = 0; index < dst.fields.size(); ++index) {
            const auto &field = dst.fields[index];
            const auto &blob = source.fields[index];
            require(blob.type == field.type && blob.elementSize == field.elementSize &&
                    blob.bytes.size() == slots * field.elementSize);
        }
    }
    require(entry == snapshot.classes.end());
}

void ComponentDataStore::RestoreArenaSnapshot(uint32_t arenaId, const ArenaSnapshot &snapshot)
{
    ValidateArenaSnapshot(arenaId, snapshot);
    auto &arena = RequireArena(arenaId);
    for (const auto &clsSnap : snapshot.classes) {
        auto &dst = arena.classes[clsSnap.classId];
        for (size_t f = 0; f < dst.fields.size(); ++f) {
            const auto &blob = clsSnap.fields[f];
            auto &field = dst.fields[f];
            field.gpuAuthoritative = false;
            if (!blob.bytes.empty()) {
                std::memcpy(field.RawBytes(), blob.bytes.data(), blob.bytes.size());
                std::fill(field.dirtyTiles.begin(), field.dirtyTiles.end(), ~uint64_t{0});
            }
        }
    }
}

uint32_t ComponentDataStore::GetClassId(const std::string &className) const
{
    const auto it = m_classNameToId.find(className);
    return it != m_classNameToId.end() ? it->second : UINT32_MAX;
}

uint32_t ComponentDataStore::GetFieldId(uint32_t classId, const std::string &fieldName) const
{
    if (classId >= m_schemas.size())
        return UINT32_MAX;
    const auto &schema = m_schemas[classId];
    const auto it = schema.fieldNameToId.find(fieldName);
    return it != schema.fieldNameToId.end() ? it->second : UINT32_MAX;
}

size_t ComponentDataStore::GetPublishedClassCount() const noexcept
{
    return static_cast<size_t>(
        std::count_if(m_schemas.begin(), m_schemas.end(), [](const ClassSchema &schema) { return !schema.retired; }));
}

ComponentDataStore::SchemaTransaction &ComponentDataStore::RequireSchemaTransaction(SchemaTransactionId transactionId)
{
    if (!m_schemaTransaction || m_schemaTransaction->id != transactionId)
        throw std::out_of_range("ComponentDataStore: invalid schema transaction id");
    return *m_schemaTransaction;
}

const ComponentDataStore::SchemaTransaction &
ComponentDataStore::RequireSchemaTransaction(SchemaTransactionId transactionId) const
{
    if (!m_schemaTransaction || m_schemaTransaction->id != transactionId)
        throw std::out_of_range("ComponentDataStore: invalid schema transaction id");
    return *m_schemaTransaction;
}

ComponentDataStore::PreparedClass &ComponentDataStore::RequirePreparedClass(SchemaTransactionId transactionId,
                                                                            PreparedClassId preparedClassId,
                                                                            bool requireMutable)
{
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (requireMutable && transaction.sealed)
        throw std::logic_error("ComponentDataStore: sealed schema transaction is immutable");
    if (preparedClassId >= transaction.classes.size() || !transaction.classes[preparedClassId].active)
        throw std::out_of_range("ComponentDataStore: invalid prepared class id");
    return transaction.classes[preparedClassId];
}

const ComponentDataStore::PreparedClass &ComponentDataStore::RequirePreparedClass(SchemaTransactionId transactionId,
                                                                                  PreparedClassId preparedClassId) const
{
    const auto &transaction = RequireSchemaTransaction(transactionId);
    if (preparedClassId >= transaction.classes.size() || !transaction.classes[preparedClassId].active)
        throw std::out_of_range("ComponentDataStore: invalid prepared class id");
    return transaction.classes[preparedClassId];
}

ComponentDataStore::FieldStorage &ComponentDataStore::RequirePreparedField(SchemaTransactionId transactionId,
                                                                           PreparedClassId preparedClassId,
                                                                           uint32_t arenaId, uint32_t fieldId,
                                                                           DataType expectedType, bool requireMutable)
{
    auto &prepared = RequirePreparedClass(transactionId, preparedClassId, requireMutable);
    if (fieldId >= prepared.schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid prepared field id");
    if (prepared.schema.fieldTypes[fieldId] != expectedType)
        throw std::invalid_argument("ComponentDataStore: prepared field type mismatch");
    return prepared.EnsureArena(arenaId).fields[fieldId];
}

const ComponentDataStore::FieldStorage &ComponentDataStore::RequirePreparedField(SchemaTransactionId transactionId,
                                                                                 PreparedClassId preparedClassId,
                                                                                 uint32_t arenaId, uint32_t fieldId,
                                                                                 DataType expectedType) const
{
    const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);
    if (fieldId >= prepared.schema.fieldTypes.size())
        throw std::out_of_range("ComponentDataStore: invalid prepared field id");
    if (prepared.schema.fieldTypes[fieldId] != expectedType)
        throw std::invalid_argument("ComponentDataStore: prepared field type mismatch");
    const auto *storage = prepared.FindArena(arenaId);
    if (!storage || fieldId >= storage->fields.size())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    return storage->fields[fieldId];
}

ComponentDataStore::SchemaTransactionId ComponentDataStore::BeginSchemaTransaction()
{
    if (m_schemaTransaction)
        throw std::logic_error("ComponentDataStore: a schema transaction is already active");

    SchemaTransactionId transactionId = m_nextSchemaTransactionId++;
    if (transactionId == 0) {
        transactionId = m_nextSchemaTransactionId++;
    }
    SchemaTransaction transaction;
    transaction.id = transactionId;
    m_schemaTransaction.emplace(std::move(transaction));
    return transactionId;
}

ComponentDataStore::PreparedClassId ComponentDataStore::PrepareClass(SchemaTransactionId transactionId,
                                                                     const std::string &className)
{
    if (className.empty())
        throw std::invalid_argument("ComponentDataStore: prepared class name cannot be empty");
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (transaction.sealed)
        throw std::logic_error("ComponentDataStore: sealed schema transaction is immutable");
    if (const auto existing = transaction.classNameToId.find(className); existing != transaction.classNameToId.end()) {
        return existing->second;
    }
    if (transaction.classes.size() >= static_cast<size_t>(InvalidPreparedClassId))
        throw std::overflow_error("ComponentDataStore: too many prepared classes");

    const auto preparedClassId = static_cast<PreparedClassId>(transaction.classes.size());
    PreparedClass prepared;
    prepared.name = className;
    transaction.classes.push_back(std::move(prepared));
    try {
        transaction.classNameToId.emplace(className, preparedClassId);
    } catch (...) {
        transaction.classes.pop_back();
        throw;
    }
    return preparedClassId;
}

uint32_t ComponentDataStore::PrepareField(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                          const std::string &fieldName, DataType type)
{
    if (fieldName.empty())
        throw std::invalid_argument("ComponentDataStore: prepared field name cannot be empty");
    (void)ElementSize(type);
    auto &prepared = RequirePreparedClass(transactionId, preparedClassId, true);
    if (const auto existing = prepared.schema.fieldNameToId.find(fieldName);
        existing != prepared.schema.fieldNameToId.end()) {
        if (prepared.schema.fieldTypes[existing->second] != type)
            throw std::invalid_argument("ComponentDataStore: prepared field re-registered with a different type");
        return existing->second;
    }

    const auto fieldId = static_cast<uint32_t>(prepared.schema.fieldTypes.size());
    prepared.schema.fieldTypes.push_back(type);
    prepared.schema.fieldFixedLengths.push_back(1u);
    prepared.schema.fieldRanges.emplace_back();
    try {
        prepared.schema.fieldNameToId.emplace(fieldName, fieldId);
        for (auto &arenaStorage : prepared.arenaStorages)
            arenaStorage.SyncSchema(prepared.schema.fieldTypes, &prepared.schema.fieldFixedLengths);
    } catch (...) {
        prepared.schema.fieldNameToId.erase(fieldName);
        prepared.schema.fieldRanges.pop_back();
        prepared.schema.fieldFixedLengths.pop_back();
        prepared.schema.fieldTypes.pop_back();
        throw;
    }
    return fieldId;
}

bool ComponentDataStore::HasPreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId) const
{
    const auto &transaction = RequireSchemaTransaction(transactionId);
    return preparedClassId < transaction.classes.size() && transaction.classes[preparedClassId].active;
}

ComponentDataStore::PreparedClassId ComponentDataStore::FindPreparedClass(SchemaTransactionId transactionId,
                                                                          const std::string &className) const
{
    const auto &transaction = RequireSchemaTransaction(transactionId);
    const auto found = transaction.classNameToId.find(className);
    return found != transaction.classNameToId.end() ? found->second : InvalidPreparedClassId;
}

uint32_t ComponentDataStore::GetPreparedFieldId(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                                const std::string &fieldName) const
{
    const auto &schema = RequirePreparedClass(transactionId, preparedClassId).schema;
    const auto found = schema.fieldNameToId.find(fieldName);
    return found != schema.fieldNameToId.end() ? found->second : UINT32_MAX;
}

bool ComponentDataStore::DiscardPreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId)
{
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (transaction.sealed)
        throw std::logic_error("ComponentDataStore: cannot discard a class after schema transaction seal");
    if (preparedClassId >= transaction.classes.size() || !transaction.classes[preparedClassId].active)
        return false;

    auto &prepared = transaction.classes[preparedClassId];
    transaction.classNameToId.erase(prepared.name);
    prepared.name.clear();
    prepared.schema = ClassSchema{};
    prepared.arenaStorages.clear();
    prepared.active = false;
    return true;
}

void ComponentDataStore::ReservePreparedClass(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                              size_t capacity)
{
    const uint32_t arenaId = ActiveArenaId();
    (void)RequireArena(arenaId);
    RequirePreparedClass(transactionId, preparedClassId, true).EnsureArena(arenaId).GrowTo(capacity);
}

ComponentDataStore::SlotHandle ComponentDataStore::AllocatePreparedSlot(SchemaTransactionId transactionId,
                                                                        PreparedClassId preparedClassId)
{
    const uint32_t arenaId = ActiveArenaId();
    auto &arena = RequireArena(arenaId);
    auto &prepared = RequirePreparedClass(transactionId, preparedClassId, true);
    return AllocateSlotInStorage(arena, arenaId, prepared.EnsureArena(arenaId), false);
}

void ComponentDataStore::ReleasePreparedSlot(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                             SlotHandle handle)
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    (void)RequireArena(arenaId);
    auto &prepared = RequirePreparedClass(transactionId, preparedClassId, true);
    ReleaseSlotInStorage(prepared.EnsureArena(arenaId), handle);
}

bool ComponentDataStore::IsPreparedSlotAlive(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                             SlotHandle handle) const
{
    if (!handle.IsValid())
        return false;
    const uint32_t arenaId = UnpackArena(handle);
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        return false;
    const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);
    const auto *storage = prepared.FindArena(arenaId);
    return storage && IsAliveInStorage(*storage, handle);
}

namespace
{
bool IsScalarNumericDataType(ComponentDataStore::DataType t) noexcept
{
    using DT = ComponentDataStore::DataType;
    switch (t) {
    case DT::Float64:
    case DT::Float32:
    case DT::Float16:
    case DT::BFloat16:
    case DT::Int64:
    case DT::Int32:
    case DT::UInt32:
    case DT::UInt64:
    case DT::Int16:
    case DT::UInt16:
    case DT::Int8:
    case DT::UInt8:
        return true;
    default:
        return false;
    }
}

bool IsFloatDataType(ComponentDataStore::DataType t) noexcept
{
    using DT = ComponentDataStore::DataType;
    return t == DT::Float64 || t == DT::Float32 || t == DT::Float16 || t == DT::BFloat16;
}

bool IsCompatibleMigration(ComponentDataStore::DataType src, ComponentDataStore::DataType dst) noexcept
{
    if (src == dst)
        return true;
    if (IsFloatDataType(dst) && IsScalarNumericDataType(src))
        return true;
    if (!IsFloatDataType(src) && IsScalarNumericDataType(src) && !IsFloatDataType(dst) && IsScalarNumericDataType(dst))
        return true;
    return false;
}
} // namespace

ComponentDataStore::SlotHandle
ComponentDataStore::MigrateSlotToPrepared(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                          uint32_t sourceClassId, SlotHandle sourceHandle,
                                          const FieldMigration *fieldMigrations, size_t migrationCount)
{
    auto &prepared = RequirePreparedClass(transactionId, preparedClassId, true);
    const auto &sourceSchema = RequireSchema(sourceClassId);
    if (!sourceHandle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(sourceHandle);
    const uint32_t sourceLocalSlot = UnpackSlot(sourceHandle);
    auto &arena = RequireArena(arenaId);
    const auto &sourceStorage = RequireArenaClass(arenaId, sourceClassId);
    RequireAlive(sourceStorage, sourceLocalSlot, sourceHandle.generation);
    if (migrationCount != 0 && fieldMigrations == nullptr)
        throw std::invalid_argument("ComponentDataStore: migration map cannot be null");

    std::vector<uint8_t> destinationSeen(prepared.schema.fieldTypes.size(), 0);
    for (size_t i = 0; i < migrationCount; ++i) {
        const auto &migration = fieldMigrations[i];
        if (migration.sourceFieldId >= sourceSchema.fieldTypes.size() ||
            migration.destinationFieldId >= prepared.schema.fieldTypes.size()) {
            throw std::out_of_range("ComponentDataStore: migration field id is invalid");
        }
        if (destinationSeen[migration.destinationFieldId] != 0)
            throw std::invalid_argument("ComponentDataStore: migration writes a destination field more than once");
        destinationSeen[migration.destinationFieldId] = 1;
        const auto sourceType = sourceSchema.fieldTypes[migration.sourceFieldId];
        const auto destinationType = prepared.schema.fieldTypes[migration.destinationFieldId];
        if (!IsCompatibleMigration(sourceType, destinationType)) {
            throw std::invalid_argument("ComponentDataStore: incompatible field migration type");
        }
    }

    auto readAsDouble = [&](const FieldStorage &f, uint32_t s) -> double {
        switch (f.type) {
        case DataType::Float64:
            return f.At<double>(s);
        case DataType::Float32:
            return static_cast<double>(f.At<float>(s));
        case DataType::Float16:
            return static_cast<double>(Float16BitsToFloat32(f.At<uint16_t>(s)));
        case DataType::BFloat16:
            return static_cast<double>(BFloat16BitsToFloat32(f.At<uint16_t>(s)));
        case DataType::Int64:
            return static_cast<double>(f.At<int64_t>(s));
        case DataType::Int32:
            return static_cast<double>(f.At<int32_t>(s));
        case DataType::UInt32:
            return static_cast<double>(f.At<uint32_t>(s));
        case DataType::UInt64:
            return static_cast<double>(f.At<uint64_t>(s));
        case DataType::Int16:
            return static_cast<double>(f.At<int16_t>(s));
        case DataType::UInt16:
            return static_cast<double>(f.At<uint16_t>(s));
        case DataType::Int8:
            return static_cast<double>(f.At<int8_t>(s));
        case DataType::UInt8:
            return static_cast<double>(f.At<uint8_t>(s));
        default:
            return 0.0;
        }
    };

    auto readAsInt64 = [&](const FieldStorage &f, uint32_t s) -> int64_t {
        switch (f.type) {
        case DataType::Int64:
            return f.At<int64_t>(s);
        case DataType::Int32:
            return static_cast<int64_t>(f.At<int32_t>(s));
        case DataType::UInt32:
            return static_cast<int64_t>(f.At<uint32_t>(s));
        case DataType::UInt64:
            return static_cast<int64_t>(f.At<uint64_t>(s));
        case DataType::Int16:
            return static_cast<int64_t>(f.At<int16_t>(s));
        case DataType::UInt16:
            return static_cast<int64_t>(f.At<uint16_t>(s));
        case DataType::Int8:
            return static_cast<int64_t>(f.At<int8_t>(s));
        case DataType::UInt8:
            return static_cast<int64_t>(f.At<uint8_t>(s));
        default:
            return 0;
        }
    };

    auto &destinationStorage = prepared.EnsureArena(arenaId);
    const SlotHandle destinationHandle = AllocateSlotInStorage(arena, arenaId, destinationStorage, false);
    const uint32_t dstLocalSlot = UnpackSlot(destinationHandle);
    for (size_t i = 0; i < migrationCount; ++i) {
        const auto &migration = fieldMigrations[i];
        const auto &source = sourceStorage.fields[migration.sourceFieldId];
        auto &destination = destinationStorage.fields[migration.destinationFieldId];
        if (source.type == destination.type) {
            std::memcpy(reinterpret_cast<char *>(&destination.At<uint8_t>(dstLocalSlot)),
                        reinterpret_cast<const char *>(&source.At<uint8_t>(sourceLocalSlot)), source.elementSize);
            continue;
        }
        if (IsFloatDataType(destination.type)) {
            const double val = readAsDouble(source, sourceLocalSlot);
            switch (destination.type) {
            case DataType::Float64:
                destination.At<double>(dstLocalSlot) = val;
                break;
            case DataType::Float32:
                destination.At<float>(dstLocalSlot) = SafeDoubleToFloat32(val);
                break;
            case DataType::Float16:
                destination.At<uint16_t>(dstLocalSlot) = Float32ToFloat16Bits(SafeDoubleToFloat32(val));
                break;
            case DataType::BFloat16:
                destination.At<uint16_t>(dstLocalSlot) = Float32ToBFloat16Bits(SafeDoubleToFloat32(val));
                break;
            default:
                break;
            }
            continue;
        }
        const int64_t ival = readAsInt64(source, sourceLocalSlot);
        switch (destination.type) {
        case DataType::Int64:
            destination.At<int64_t>(dstLocalSlot) = ival;
            break;
        case DataType::Int32:
            destination.At<int32_t>(dstLocalSlot) = static_cast<int32_t>(
                std::clamp<int64_t>(ival, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
            break;
        case DataType::UInt32:
            destination.At<uint32_t>(dstLocalSlot) = static_cast<uint32_t>(
                std::clamp<int64_t>(ival, 0, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
            break;
        case DataType::UInt64:
            destination.At<uint64_t>(dstLocalSlot) = ival < 0 ? 0ull : static_cast<uint64_t>(ival);
            break;
        case DataType::Int16:
            destination.At<int16_t>(dstLocalSlot) = static_cast<int16_t>(
                std::clamp<int64_t>(ival, std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::max()));
            break;
        case DataType::UInt16:
            destination.At<uint16_t>(dstLocalSlot) = static_cast<uint16_t>(
                std::clamp<int64_t>(ival, 0, static_cast<int64_t>(std::numeric_limits<uint16_t>::max())));
            break;
        case DataType::Int8:
            destination.At<int8_t>(dstLocalSlot) = static_cast<int8_t>(
                std::clamp<int64_t>(ival, std::numeric_limits<int8_t>::min(), std::numeric_limits<int8_t>::max()));
            break;
        case DataType::UInt8:
            destination.At<uint8_t>(dstLocalSlot) = static_cast<uint8_t>(
                std::clamp<int64_t>(ival, 0, static_cast<int64_t>(std::numeric_limits<uint8_t>::max())));
            break;
        default:
            break;
        }
    }
    return destinationHandle;
}

#define INX_CDS_PREPARED_SCALAR_ACCESSORS(Name, CppType, StoreType)                                                    \
    CppType ComponentDataStore::GetPrepared##Name(SchemaTransactionId transactionId, PreparedClassId preparedClassId,  \
                                                  uint32_t fieldId, SlotHandle handle) const                           \
    {                                                                                                                  \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        (void)RequireArena(arenaId);                                                                                   \
        const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);                                   \
        const auto *storage = prepared.FindArena(arenaId);                                                             \
        if (!storage)                                                                                                  \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        RequireAlive(*storage, UnpackSlot(handle), handle.generation);                                                 \
        return RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::StoreType)             \
            .At<CppType>(UnpackSlot(handle));                                                                          \
    }                                                                                                                  \
    void ComponentDataStore::SetPrepared##Name(SchemaTransactionId transactionId, PreparedClassId preparedClassId,     \
                                               uint32_t fieldId, SlotHandle handle, CppType value)                     \
    {                                                                                                                  \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        (void)RequireArena(arenaId);                                                                                   \
        auto &storage = RequirePreparedClass(transactionId, preparedClassId, true).EnsureArena(arenaId);               \
        RequireAlive(storage, UnpackSlot(handle), handle.generation);                                                  \
        RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::StoreType, true)              \
            .At<CppType>(UnpackSlot(handle)) = value;                                                                  \
    }

INX_CDS_PREPARED_SCALAR_ACCESSORS(Float, double, Float64)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Int, int64_t, Int64)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Float32, float, Float32)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Int32, int32_t, Int32)
INX_CDS_PREPARED_SCALAR_ACCESSORS(UInt32, uint32_t, UInt32)
INX_CDS_PREPARED_SCALAR_ACCESSORS(UInt64, uint64_t, UInt64)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Float16, uint16_t, Float16)
INX_CDS_PREPARED_SCALAR_ACCESSORS(BFloat16, uint16_t, BFloat16)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Int16, int16_t, Int16)
INX_CDS_PREPARED_SCALAR_ACCESSORS(UInt16, uint16_t, UInt16)
INX_CDS_PREPARED_SCALAR_ACCESSORS(Int8, int8_t, Int8)
INX_CDS_PREPARED_SCALAR_ACCESSORS(UInt8, uint8_t, UInt8)

#undef INX_CDS_PREPARED_SCALAR_ACCESSORS

bool ComponentDataStore::GetPreparedBool(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                         uint32_t fieldId, SlotHandle handle) const
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    (void)RequireArena(arenaId);
    const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);
    const auto *storage = prepared.FindArena(arenaId);
    if (!storage)
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    RequireAlive(*storage, UnpackSlot(handle), handle.generation);
    return RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::Bool)
               .At<uint8_t>(UnpackSlot(handle)) != 0;
}

void ComponentDataStore::SetPreparedBool(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                         uint32_t fieldId, SlotHandle handle, bool value)
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    (void)RequireArena(arenaId);
    auto &storage = RequirePreparedClass(transactionId, preparedClassId, true).EnsureArena(arenaId);
    RequireAlive(storage, UnpackSlot(handle), handle.generation);
    RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::Bool, true)
        .At<uint8_t>(UnpackSlot(handle)) = value ? 1 : 0;
}

#define INX_CDS_PREPARED_VECTOR_ACCESSORS(Dim, StoreType)                                                              \
    void ComponentDataStore::GetPreparedVec##Dim(SchemaTransactionId transactionId, PreparedClassId preparedClassId,   \
                                                 uint32_t fieldId, SlotHandle handle, float out[Dim]) const            \
    {                                                                                                                  \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        (void)RequireArena(arenaId);                                                                                   \
        const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);                                   \
        const auto *storage = prepared.FindArena(arenaId);                                                             \
        if (!storage)                                                                                                  \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        RequireAlive(*storage, UnpackSlot(handle), handle.generation);                                                 \
        const float *source =                                                                                          \
            RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::StoreType)                \
                .FloatsAt(UnpackSlot(handle));                                                                         \
        std::copy_n(source, Dim, out);                                                                                 \
    }                                                                                                                  \
    void ComponentDataStore::SetPreparedVec##Dim(SchemaTransactionId transactionId, PreparedClassId preparedClassId,   \
                                                 uint32_t fieldId, SlotHandle handle, const float in[Dim])             \
    {                                                                                                                  \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        (void)RequireArena(arenaId);                                                                                   \
        auto &storage = RequirePreparedClass(transactionId, preparedClassId, true).EnsureArena(arenaId);               \
        RequireAlive(storage, UnpackSlot(handle), handle.generation);                                                  \
        float *destination =                                                                                           \
            RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::StoreType, true)          \
                .FloatsAt(UnpackSlot(handle));                                                                         \
        std::copy_n(in, Dim, destination);                                                                             \
    }

INX_CDS_PREPARED_VECTOR_ACCESSORS(2, Vec2)
INX_CDS_PREPARED_VECTOR_ACCESSORS(3, Vec3)
INX_CDS_PREPARED_VECTOR_ACCESSORS(4, Vec4)

void ComponentDataStore::GetPreparedMat4(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                         uint32_t fieldId, SlotHandle handle, float out[16]) const
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    (void)RequireArena(arenaId);
    const auto &prepared = RequirePreparedClass(transactionId, preparedClassId);
    const auto *storage = prepared.FindArena(arenaId);
    if (!storage)
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    RequireAlive(*storage, UnpackSlot(handle), handle.generation);
    const float *source = RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::Mat4)
                              .FloatsAt(UnpackSlot(handle));
    std::copy_n(source, 16, out);
}

void ComponentDataStore::SetPreparedMat4(SchemaTransactionId transactionId, PreparedClassId preparedClassId,
                                         uint32_t fieldId, SlotHandle handle, const float in[16])
{
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    (void)RequireArena(arenaId);
    auto &storage = RequirePreparedClass(transactionId, preparedClassId, true).EnsureArena(arenaId);
    RequireAlive(storage, UnpackSlot(handle), handle.generation);
    float *destination = RequirePreparedField(transactionId, preparedClassId, arenaId, fieldId, DataType::Mat4, true)
                             .FloatsAt(UnpackSlot(handle));
    std::copy_n(in, 16, destination);
}

#undef INX_CDS_PREPARED_VECTOR_ACCESSORS

ComponentDataStore::SchemaCommitMap ComponentDataStore::SealSchemaTransaction(SchemaTransactionId transactionId)
{
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (transaction.sealed)
        return transaction.commitMap;

    size_t activeCount = 0;
    for (const auto &prepared : transaction.classes)
        activeCount += prepared.active ? 1U : 0U;
    if (activeCount > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - m_schemas.size())
        throw std::overflow_error("ComponentDataStore: published class id space exhausted");

    auto publishedNameMap = m_classNameToId;
    publishedNameMap.reserve(publishedNameMap.size() + activeCount);
    SchemaCommitMap commitMap;
    commitMap.reserve(activeCount);
    std::vector<uint32_t> reusableClassIds = m_freeClassIds;
    std::sort(reusableClassIds.begin(), reusableClassIds.end());
    size_t reusableIndex = 0;
    uint32_t nextClassId = static_cast<uint32_t>(m_schemas.size());
    for (PreparedClassId preparedClassId = 0; preparedClassId < transaction.classes.size(); ++preparedClassId) {
        const auto &prepared = transaction.classes[preparedClassId];
        if (!prepared.active)
            continue;
        const uint32_t classId =
            reusableIndex < reusableClassIds.size() ? reusableClassIds[reusableIndex++] : nextClassId++;
        publishedNameMap.insert_or_assign(prepared.name, classId);
        commitMap.emplace(preparedClassId, classId);
    }

    m_schemas.reserve(std::max(m_schemas.size(), static_cast<size_t>(nextClassId)));
    transaction.publishedNameMap = std::move(publishedNameMap);
    transaction.commitMap = std::move(commitMap);
    transaction.sealed = true;
    return transaction.commitMap;
}

uint32_t ComponentDataStore::GetPreparedFinalClassId(SchemaTransactionId transactionId,
                                                     PreparedClassId preparedClassId) const
{
    const auto &transaction = RequireSchemaTransaction(transactionId);
    if (!transaction.sealed)
        return UINT32_MAX;
    const auto found = transaction.commitMap.find(preparedClassId);
    return found != transaction.commitMap.end() ? found->second : UINT32_MAX;
}

ComponentDataStore::SchemaCommitMap ComponentDataStore::CommitSchemaTransaction(SchemaTransactionId transactionId)
{
    SchemaCommitMap result = SealSchemaTransaction(transactionId);
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (transaction.committed)
        return result;
    static_assert(std::is_nothrow_move_constructible_v<ClassStorage>);

    transaction.classCountBeforeCommit = m_schemas.size();
    transaction.freeClassIdsBeforeCommit = m_freeClassIds;
    std::vector<uint8_t> reusedClassIds(m_schemas.size(), 0);
    for (PreparedClassId preparedClassId = 0; preparedClassId < transaction.classes.size(); ++preparedClassId) {
        const auto &prepared = transaction.classes[preparedClassId];
        if (!prepared.active)
            continue;
        const auto committed = transaction.commitMap.find(preparedClassId);
        if (committed == transaction.commitMap.end())
            throw std::logic_error("ComponentDataStore: sealed schema publication order changed");
        if (committed->second < m_schemas.size()) {
            if (std::find(m_freeClassIds.begin(), m_freeClassIds.end(), committed->second) == m_freeClassIds.end()) {
                throw std::logic_error("ComponentDataStore: sealed schema reused a live class id");
            }
            reusedClassIds[committed->second] = 1;
        }
    }

    uint32_t largestClassId = static_cast<uint32_t>(m_schemas.size());
    for (const auto &[preparedClassId, classId] : transaction.commitMap) {
        (void)preparedClassId;
        largestClassId = std::max(largestClassId, classId + 1);
    }
    m_schemas.resize(largestClassId);
    for (auto &arena : m_arenas) {
        if (arena && arena->active && arena->classes.size() < largestClassId)
            arena->classes.resize(largestClassId);
    }
    for (auto &prepared : transaction.classes) {
        if (!prepared.active)
            continue;
        const auto preparedIdx = static_cast<PreparedClassId>(&prepared - transaction.classes.data());
        const auto committed = transaction.commitMap.find(preparedIdx);
        if (committed == transaction.commitMap.end())
            throw std::logic_error("ComponentDataStore: prepared schema publication order changed");
        const uint32_t classId = committed->second;
        if (classId < transaction.classCountBeforeCommit)
            transaction.overwrittenSchemas.emplace(classId, std::move(m_schemas[classId]));
        m_schemas[classId] = prepared.schema;
        m_schemas[classId].retired = false;

        prepared.arenaStorages.resize(m_arenas.size());
        for (size_t arenaId = 0; arenaId < m_arenas.size(); ++arenaId) {
            if (!m_arenas[arenaId] || !m_arenas[arenaId]->active)
                continue;
            prepared.arenaStorages[arenaId].SyncSchema(m_schemas[classId].fieldTypes,
                                                       &m_schemas[classId].fieldFixedLengths);
            std::swap(m_arenas[arenaId]->classes[classId], prepared.arenaStorages[arenaId]);
        }
        transaction.committedClassIds.push_back(classId);
        ++transaction.committedClassCount;
    }
    m_freeClassIds.erase(std::remove_if(m_freeClassIds.begin(), m_freeClassIds.end(),
                                        [&](uint32_t classId) {
                                            return classId < reusedClassIds.size() && reusedClassIds[classId] != 0;
                                        }),
                         m_freeClassIds.end());
    for (const auto &prepared : transaction.classes) {
        if (prepared.active)
            MarkSupersededLayouts(transaction, prepared.name);
    }
    m_classNameToId.swap(transaction.publishedNameMap);
    transaction.committed = true;
    return result;
}

bool ComponentDataStore::FinalizeSchemaTransaction(SchemaTransactionId transactionId)
{
    auto &transaction = RequireSchemaTransaction(transactionId);
    if (!transaction.committed)
        throw std::logic_error("ComponentDataStore: cannot finalize an uncommitted schema transaction");
    for (auto iterator = m_classNameToId.begin(); iterator != m_classNameToId.end();) {
        if (std::find(transaction.retiredClassIds.begin(), transaction.retiredClassIds.end(), iterator->second) !=
            transaction.retiredClassIds.end()) {
            iterator = m_classNameToId.erase(iterator);
        } else {
            ++iterator;
        }
    }
    for (const uint32_t classId : transaction.retiredClassIds)
        ReclaimRetiredClass(classId);
    m_schemaTransaction.reset();
    return true;
}

bool ComponentDataStore::RollbackSchemaTransaction(SchemaTransactionId transactionId) noexcept
{
    if (!m_schemaTransaction || m_schemaTransaction->id != transactionId)
        return false;
    if (m_schemaTransaction->committed) {
        auto &transaction = *m_schemaTransaction;
        for (const auto &[preparedClassId, classId] : transaction.commitMap) {
            if (preparedClassId >= transaction.classes.size() || !transaction.classes[preparedClassId].active)
                return false;
            auto &prepared = transaction.classes[preparedClassId];
            for (size_t arenaId = 0; arenaId < m_arenas.size(); ++arenaId) {
                if (!m_arenas[arenaId] || !m_arenas[arenaId]->active || classId >= m_arenas[arenaId]->classes.size())
                    continue;
                if (arenaId < prepared.arenaStorages.size())
                    m_arenas[arenaId]->classes[classId] = std::move(prepared.arenaStorages[arenaId]);
                else
                    m_arenas[arenaId]->classes[classId] = ClassStorage{};
            }
            if (classId < transaction.classCountBeforeCommit) {
                if (const auto prev = transaction.overwrittenSchemas.find(classId);
                    prev != transaction.overwrittenSchemas.end()) {
                    m_schemas[classId] = std::move(prev->second);
                }
                m_schemas[classId].retired = true;
            }
        }
        if (transaction.classCountBeforeCommit > m_schemas.size())
            return false;
        m_schemas.resize(transaction.classCountBeforeCommit);
        for (auto &arena : m_arenas) {
            if (arena && arena->classes.size() > transaction.classCountBeforeCommit)
                arena->classes.resize(transaction.classCountBeforeCommit);
        }
        m_freeClassIds = transaction.freeClassIdsBeforeCommit;
        for (const uint32_t classId : transaction.retiredClassIds) {
            if (classId < m_schemas.size())
                m_schemas[classId].retired = false;
        }
        m_classNameToId.swap(transaction.publishedNameMap);
    }
    m_schemaTransaction.reset();
    return true;
}

bool ComponentDataStore::IsSchemaTransactionActive(SchemaTransactionId transactionId) const noexcept
{
    return m_schemaTransaction && m_schemaTransaction->id == transactionId;
}

ComponentDataStore::SlotHandle ComponentDataStore::AllocateSlot(uint32_t classId)
{
    const auto &schema = RequireSchema(classId);
    const uint32_t arenaId = ActiveArenaId();
    auto &arena = RequireArena(arenaId);
    auto &storage = RequireArenaClass(arenaId, classId);
    for (size_t f = 0; f < storage.fields.size(); ++f) {
        if (storage.fields[f].gpuAuthoritative)
            SyncGpuFieldIfNeeded(arenaId, classId, static_cast<uint32_t>(f));
    }
    return AllocateSlotInStorage(arena, arenaId, storage, schema.retired);
}

void ComponentDataStore::ReleaseSlot(uint32_t classId, SlotHandle handle)
{
    const auto &schema = RequireSchema(classId);
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    auto &storage = RequireArenaClass(arenaId, classId);
    ReleaseSlotInStorage(storage, handle);
    if (schema.retired && storage.aliveCount == 0 && !m_schemaTransaction)
        ReclaimRetiredClass(classId);
}

void ComponentDataStore::ReserveClass(uint32_t classId, size_t capacity)
{
    RequireArenaClass(ActiveArenaId(), classId).GrowTo(capacity);
}

size_t ComponentDataStore::GetClassCapacity(uint32_t classId) const
{
    return RequireArenaClass(ActiveArenaId(), classId).capacity;
}

size_t ComponentDataStore::GetClassAliveCount(uint32_t classId) const
{
    (void)RequireSchema(classId);
    return TotalAliveAcrossArenas(classId);
}

bool ComponentDataStore::IsAlive(uint32_t classId, SlotHandle handle) const
{
    if (classId >= m_schemas.size() || !handle.IsValid())
        return false;
    const uint32_t arenaId = UnpackArena(handle);
    if (arenaId >= m_arenas.size() || !m_arenas[arenaId] || !m_arenas[arenaId]->active)
        return false;
    const auto &arena = *m_arenas[arenaId];
    if (classId >= arena.classes.size())
        return false;
    return IsAliveInStorage(arena.classes[classId], handle);
}

#define INX_CDS_SCALAR_ACCESSORS(Name, CppType, StoreType)                                                             \
    CppType ComponentDataStore::Get##Name(uint32_t classId, uint32_t fieldId, SlotHandle handle) const                 \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        const uint32_t localSlot = UnpackSlot(handle);                                                                 \
        const auto &storage = RequireArenaClass(arenaId, classId);                                                     \
        RequireAlive(storage, localSlot, handle.generation);                                                           \
        if (storage.fields[fieldId].gpuAuthoritative)                                                                  \
            SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                           \
        return storage.fields[fieldId].At<CppType>(localSlot);                                                         \
    }                                                                                                                  \
    void ComponentDataStore::Set##Name(uint32_t classId, uint32_t fieldId, SlotHandle handle, CppType value)           \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        const uint32_t localSlot = UnpackSlot(handle);                                                                 \
        auto &storage = RequireArenaClass(arenaId, classId);                                                           \
        RequireAlive(storage, localSlot, handle.generation);                                                           \
        if (storage.fields[fieldId].gpuAuthoritative)                                                                  \
            SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                           \
        auto &field = storage.fields[fieldId];                                                                         \
        field.At<CppType>(localSlot) = value;                                                                          \
        field.MarkDirty(localSlot);                                                                                    \
    }

INX_CDS_SCALAR_ACCESSORS(Float, double, Float64)
INX_CDS_SCALAR_ACCESSORS(Int, int64_t, Int64)
INX_CDS_SCALAR_ACCESSORS(Float32, float, Float32)
INX_CDS_SCALAR_ACCESSORS(Int32, int32_t, Int32)
INX_CDS_SCALAR_ACCESSORS(UInt32, uint32_t, UInt32)
INX_CDS_SCALAR_ACCESSORS(UInt64, uint64_t, UInt64)
INX_CDS_SCALAR_ACCESSORS(Float16, uint16_t, Float16)
INX_CDS_SCALAR_ACCESSORS(BFloat16, uint16_t, BFloat16)
INX_CDS_SCALAR_ACCESSORS(Int16, int16_t, Int16)
INX_CDS_SCALAR_ACCESSORS(UInt16, uint16_t, UInt16)
INX_CDS_SCALAR_ACCESSORS(Int8, int8_t, Int8)
INX_CDS_SCALAR_ACCESSORS(UInt8, uint8_t, UInt8)

bool ComponentDataStore::GetBool(uint32_t classId, uint32_t fieldId, SlotHandle handle) const
{
    ValidateSchemaField(classId, fieldId, DataType::Bool);
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    const uint32_t localSlot = UnpackSlot(handle);
    const auto &storage = RequireArenaClass(arenaId, classId);
    RequireAlive(storage, localSlot, handle.generation);
    if (storage.fields[fieldId].gpuAuthoritative)
        SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    return storage.fields[fieldId].At<uint8_t>(localSlot) != 0;
}

void ComponentDataStore::SetBool(uint32_t classId, uint32_t fieldId, SlotHandle handle, bool value)
{
    ValidateSchemaField(classId, fieldId, DataType::Bool);
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    const uint32_t localSlot = UnpackSlot(handle);
    auto &storage = RequireArenaClass(arenaId, classId);
    RequireAlive(storage, localSlot, handle.generation);
    if (storage.fields[fieldId].gpuAuthoritative)
        SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    storage.fields[fieldId].At<uint8_t>(localSlot) = value ? 1 : 0;
    storage.fields[fieldId].MarkDirty(localSlot);
}

#undef INX_CDS_SCALAR_ACCESSORS

#define INX_CDS_VECTOR_ACCESSORS(Dim, StoreType)                                                                       \
    void ComponentDataStore::GetVec##Dim(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[Dim]) const  \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        const uint32_t localSlot = UnpackSlot(handle);                                                                 \
        const auto &storage = RequireArenaClass(arenaId, classId);                                                     \
        RequireAlive(storage, localSlot, handle.generation);                                                           \
        if (storage.fields[fieldId].gpuAuthoritative)                                                                  \
            SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                           \
        const float *source = storage.fields[fieldId].FloatsAt(localSlot);                                             \
        std::copy_n(source, Dim, out);                                                                                 \
    }                                                                                                                  \
    void ComponentDataStore::SetVec##Dim(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[Dim])   \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (!handle.IsValid())                                                                                         \
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                              \
        const uint32_t arenaId = UnpackArena(handle);                                                                  \
        const uint32_t localSlot = UnpackSlot(handle);                                                                 \
        auto &storage = RequireArenaClass(arenaId, classId);                                                           \
        RequireAlive(storage, localSlot, handle.generation);                                                           \
        if (storage.fields[fieldId].gpuAuthoritative)                                                                  \
            SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                           \
        float *destination = storage.fields[fieldId].FloatsAt(localSlot);                                              \
        std::copy_n(in, Dim, destination);                                                                             \
        storage.fields[fieldId].MarkDirty(localSlot);                                                                  \
    }

INX_CDS_VECTOR_ACCESSORS(2, Vec2)
INX_CDS_VECTOR_ACCESSORS(3, Vec3)
INX_CDS_VECTOR_ACCESSORS(4, Vec4)

void ComponentDataStore::GetMat4(uint32_t classId, uint32_t fieldId, SlotHandle handle, float out[16]) const
{
    ValidateSchemaField(classId, fieldId, DataType::Mat4);
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    const uint32_t localSlot = UnpackSlot(handle);
    const auto &storage = RequireArenaClass(arenaId, classId);
    RequireAlive(storage, localSlot, handle.generation);
    if (storage.fields[fieldId].gpuAuthoritative)
        SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    std::copy_n(storage.fields[fieldId].FloatsAt(localSlot), 16, out);
}

void ComponentDataStore::SetMat4(uint32_t classId, uint32_t fieldId, SlotHandle handle, const float in[16])
{
    ValidateSchemaField(classId, fieldId, DataType::Mat4);
    if (!handle.IsValid())
        throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
    const uint32_t arenaId = UnpackArena(handle);
    const uint32_t localSlot = UnpackSlot(handle);
    auto &storage = RequireArenaClass(arenaId, classId);
    RequireAlive(storage, localSlot, handle.generation);
    if (storage.fields[fieldId].gpuAuthoritative)
        SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
    std::copy_n(in, 16, storage.fields[fieldId].FloatsAt(localSlot));
    storage.fields[fieldId].MarkDirty(localSlot);
}

#undef INX_CDS_VECTOR_ACCESSORS

#define INX_CDS_SCALAR_BATCH(Name, CppType, StoreType)                                                                 \
    void ComponentDataStore::Gather##Name(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count, \
                                          CppType *out) const                                                          \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (count == 0)                                                                                                \
            return;                                                                                                    \
        uint32_t cachedArenaId = UINT32_MAX;                                                                           \
        const ClassStorage *cachedStorage = nullptr;                                                                   \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            if (!h.IsValid())                                                                                          \
                throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                          \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedStorage = &RequireArenaClass(arenaId, classId);                                                  \
                if (cachedStorage->fields[fieldId].gpuAuthoritative)                                                   \
                    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                   \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);                                                 \
        }                                                                                                              \
        cachedArenaId = UINT32_MAX;                                                                                    \
        const FieldStorage *cachedField = nullptr;                                                                     \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];                                    \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            out[i] = cachedField->At<CppType>(UnpackSlot(h));                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    void ComponentDataStore::Scatter##Name(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,              \
                                           size_t count, const CppType *in)                                            \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (count == 0)                                                                                                \
            return;                                                                                                    \
        uint32_t cachedArenaId = UINT32_MAX;                                                                           \
        ClassStorage *cachedStorage = nullptr;                                                                         \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            if (!h.IsValid())                                                                                          \
                throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                          \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedStorage = &RequireArenaClass(arenaId, classId);                                                  \
                if (cachedStorage->fields[fieldId].gpuAuthoritative)                                                   \
                    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                   \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);                                                 \
        }                                                                                                              \
        cachedArenaId = UINT32_MAX;                                                                                    \
        FieldStorage *cachedField = nullptr;                                                                           \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];                                    \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            const uint32_t localSlot = UnpackSlot(h);                                                                  \
            cachedField->At<CppType>(localSlot) = in[i];                                                               \
            cachedField->MarkDirty(localSlot);                                                                         \
        }                                                                                                              \
    }

INX_CDS_SCALAR_BATCH(Float, double, Float64)
INX_CDS_SCALAR_BATCH(Int, int64_t, Int64)
INX_CDS_SCALAR_BATCH(Bool, uint8_t, Bool)
INX_CDS_SCALAR_BATCH(Float32, float, Float32)
INX_CDS_SCALAR_BATCH(Int32, int32_t, Int32)
INX_CDS_SCALAR_BATCH(UInt32, uint32_t, UInt32)
INX_CDS_SCALAR_BATCH(UInt64, uint64_t, UInt64)
INX_CDS_SCALAR_BATCH(Float16, uint16_t, Float16)
INX_CDS_SCALAR_BATCH(BFloat16, uint16_t, BFloat16)
INX_CDS_SCALAR_BATCH(Int16, int16_t, Int16)
INX_CDS_SCALAR_BATCH(UInt16, uint16_t, UInt16)
INX_CDS_SCALAR_BATCH(Int8, int8_t, Int8)
INX_CDS_SCALAR_BATCH(UInt8, uint8_t, UInt8)

#undef INX_CDS_SCALAR_BATCH

#define INX_CDS_VECTOR_BATCH(Dim, StoreType)                                                                           \
    void ComponentDataStore::GatherVec##Dim(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,             \
                                            size_t count, float *out) const                                            \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (count == 0)                                                                                                \
            return;                                                                                                    \
        uint32_t cachedArenaId = UINT32_MAX;                                                                           \
        const ClassStorage *cachedStorage = nullptr;                                                                   \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            if (!h.IsValid())                                                                                          \
                throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                          \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedStorage = &RequireArenaClass(arenaId, classId);                                                  \
                if (cachedStorage->fields[fieldId].gpuAuthoritative)                                                   \
                    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                   \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);                                                 \
        }                                                                                                              \
        cachedArenaId = UINT32_MAX;                                                                                    \
        const FieldStorage *cachedField = nullptr;                                                                     \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];                                    \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            std::copy_n(cachedField->FloatsAt(UnpackSlot(h)), Dim, out + i * Dim);                                     \
        }                                                                                                              \
    }                                                                                                                  \
    void ComponentDataStore::ScatterVec##Dim(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,            \
                                             size_t count, const float *in)                                            \
    {                                                                                                                  \
        ValidateSchemaField(classId, fieldId, DataType::StoreType);                                                    \
        if (count == 0)                                                                                                \
            return;                                                                                                    \
        uint32_t cachedArenaId = UINT32_MAX;                                                                           \
        ClassStorage *cachedStorage = nullptr;                                                                         \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            if (!h.IsValid())                                                                                          \
                throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");                          \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedStorage = &RequireArenaClass(arenaId, classId);                                                  \
                if (cachedStorage->fields[fieldId].gpuAuthoritative)                                                   \
                    SyncGpuFieldIfNeeded(arenaId, classId, fieldId);                                                   \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);                                                 \
        }                                                                                                              \
        cachedArenaId = UINT32_MAX;                                                                                    \
        FieldStorage *cachedField = nullptr;                                                                           \
        for (size_t i = 0; i < count; ++i) {                                                                           \
            const SlotHandle h = handles[i];                                                                           \
            const uint32_t arenaId = UnpackArena(h);                                                                   \
            if (arenaId != cachedArenaId) {                                                                            \
                cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];                                    \
                cachedArenaId = arenaId;                                                                               \
            }                                                                                                          \
            const uint32_t localSlot = UnpackSlot(h);                                                                  \
            std::copy_n(in + i * Dim, Dim, cachedField->FloatsAt(localSlot));                                          \
            cachedField->MarkDirty(localSlot);                                                                         \
        }                                                                                                              \
    }

INX_CDS_VECTOR_BATCH(2, Vec2)
INX_CDS_VECTOR_BATCH(3, Vec3)
INX_CDS_VECTOR_BATCH(4, Vec4)

void ComponentDataStore::GatherMat4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                                    float *out) const
{
    ValidateSchemaField(classId, fieldId, DataType::Mat4);
    if (count == 0)
        return;
    uint32_t cachedArenaId = UINT32_MAX;
    const ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    const FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        std::copy_n(cachedField->FloatsAt(UnpackSlot(h)), 16, out + i * 16);
    }
}

void ComponentDataStore::ScatterMat4(uint32_t classId, uint32_t fieldId, const SlotHandle *handles, size_t count,
                                     const float *in)
{
    ValidateSchemaField(classId, fieldId, DataType::Mat4);
    if (count == 0)
        return;
    uint32_t cachedArenaId = UINT32_MAX;
    ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        const uint32_t localSlot = UnpackSlot(h);
        std::copy_n(in + i * 16, 16, cachedField->FloatsAt(localSlot));
        cachedField->MarkDirty(localSlot);
    }
}

#undef INX_CDS_VECTOR_BATCH

void ComponentDataStore::GatherFixedListFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,
                                                size_t count, float *out) const
{
    ValidateSchemaField(classId, fieldId, DataType::Float32);
    const uint32_t fixedLen = GetFieldFixedLength(classId, fieldId);
    if (count == 0)
        return;
    uint32_t cachedArenaId = UINT32_MAX;
    const ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    const FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        std::copy_n(cachedField->FloatsAt(UnpackSlot(h)), fixedLen, out + i * fixedLen);
    }
}

void ComponentDataStore::ScatterFixedListFloat32(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,
                                                 size_t count, const float *in)
{
    ValidateSchemaField(classId, fieldId, DataType::Float32);
    const uint32_t fixedLen = GetFieldFixedLength(classId, fieldId);
    if (count == 0)
        return;
    uint32_t cachedArenaId = UINT32_MAX;
    ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        const uint32_t localSlot = UnpackSlot(h);
        std::copy_n(in + i * fixedLen, fixedLen, cachedField->FloatsAt(localSlot));
        cachedField->MarkDirty(localSlot);
    }
}

void ComponentDataStore::ScatterFloat32Clamped(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,
                                               size_t count, const float *in, float lo, float hi)
{
    ValidateSchemaField(classId, fieldId, DataType::Float32);
    if (count == 0)
        return;
    if (lo > hi)
        std::swap(lo, hi);
    uint32_t cachedArenaId = UINT32_MAX;
    ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        const uint32_t localSlot = UnpackSlot(h);
        const float v = in[i];
        cachedField->At<float>(localSlot) = std::isnan(v) ? v : std::clamp(v, lo, hi);
        cachedField->MarkDirty(localSlot);
    }
}

void ComponentDataStore::ScatterInt32Clamped(uint32_t classId, uint32_t fieldId, const SlotHandle *handles,
                                             size_t count, const int32_t *in, int32_t lo, int32_t hi)
{
    ValidateSchemaField(classId, fieldId, DataType::Int32);
    if (count == 0)
        return;
    if (lo > hi)
        std::swap(lo, hi);
    uint32_t cachedArenaId = UINT32_MAX;
    ClassStorage *cachedStorage = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        if (!h.IsValid())
            throw std::runtime_error("ComponentDataStore: stale or invalid slot handle");
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedStorage = &RequireArenaClass(arenaId, classId);
            if (cachedStorage->fields[fieldId].gpuAuthoritative)
                SyncGpuFieldIfNeeded(arenaId, classId, fieldId);
            cachedArenaId = arenaId;
        }
        RequireAlive(*cachedStorage, UnpackSlot(h), h.generation);
    }
    cachedArenaId = UINT32_MAX;
    FieldStorage *cachedField = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const SlotHandle h = handles[i];
        const uint32_t arenaId = UnpackArena(h);
        if (arenaId != cachedArenaId) {
            cachedField = &RequireArenaClass(arenaId, classId).fields[fieldId];
            cachedArenaId = arenaId;
        }
        const uint32_t localSlot = UnpackSlot(h);
        cachedField->At<int32_t>(localSlot) = std::clamp(in[i], lo, hi);
        cachedField->MarkDirty(localSlot);
    }
}

void ComponentDataStore::Clear()
{
    m_schemaTransaction.reset();
    m_schemas.clear();
    m_classNameToId.clear();
    m_freeClassIds.clear();
    for (auto &arena : m_arenas) {
        if (arena)
            arena->classes.clear();
    }
}

} // namespace infernux
