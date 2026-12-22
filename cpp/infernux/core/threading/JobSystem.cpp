/**
 * @file JobSystem.cpp
 * @brief Sharded worker pool with work stealing and event-driven wakeups.
 */

#include "JobSystem.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <limits>
#include <memory_resource>
#include <utility>

namespace infernux
{

namespace
{

std::atomic<JobSystem *> g_instance{nullptr};
std::mutex g_singletonMutex;

uint32_t ResolveWorkerCount(uint32_t requested) noexcept
{
    if (requested != 0) {
        return std::clamp<uint32_t>(requested, 1u, 32u);
    }
    const auto detected = std::thread::hardware_concurrency();
    if (detected <= 1) {
        return 1u;
    }
    return std::clamp<uint32_t>(detected - 1, 1u, 32u);
}

uint16_t DomainKey(JobDomain domain) noexcept
{
    return static_cast<uint16_t>(domain);
}

size_t PriorityIndex(JobPriority priority) noexcept
{
    return std::min<size_t>(static_cast<size_t>(priority), 3u);
}

uint64_t AtomicLoad(const std::atomic<uint64_t> &value) noexcept
{
    return value.load(std::memory_order_relaxed);
}

template <typename T> struct JobStateAllocator
{
    using value_type = T;
    // The shared control block keeps its shard allocator alive even when a
    // completed handle outlives JobSystem or is released by another thread.
    std::shared_ptr<std::pmr::synchronized_pool_resource> pool;

    explicit JobStateAllocator(std::shared_ptr<std::pmr::synchronized_pool_resource> owner) noexcept
        : pool(std::move(owner))
    {
    }
    template <typename U> JobStateAllocator(const JobStateAllocator<U> &other) noexcept : pool(other.pool)
    {
    }
    T *allocate(size_t count)
    {
        return static_cast<T *>(pool->allocate(count * sizeof(T), alignof(T)));
    }
    void deallocate(T *data, size_t count) noexcept
    {
        pool->deallocate(data, count * sizeof(T), alignof(T));
    }
    template <typename U> bool operator==(const JobStateAllocator<U> &other) const noexcept
    {
        return pool == other.pool;
    }
    template <typename U> bool operator!=(const JobStateAllocator<U> &other) const noexcept
    {
        return !(*this == other);
    }
};

void NotifyState(const std::shared_ptr<JobHandle::State> &state) noexcept
{
    if (!state) {
        return;
    }
    std::lock_guard<std::mutex> lock(state->completionMutex);
    state->completionCv.notify_all();
}

} // namespace

thread_local JobSystem::ExecutionContext *JobSystem::s_currentContext = nullptr;
thread_local JobSystem *JobSystem::s_workerSystem = nullptr;
thread_local int32_t JobSystem::s_workerIndex = -1;

struct alignas(64) JobSystem::WorkerShard
{
    mutable std::mutex mutex;
    std::atomic<size_t> count{0};
    std::array<std::deque<Task>, 4> queues;
    std::shared_ptr<std::pmr::synchronized_pool_resource> statePool =
        std::make_shared<std::pmr::synchronized_pool_resource>();
};

bool JobHandle::IsComplete() const noexcept
{
    if (!m_state) {
        return true;
    }
    if (m_state->remaining.load(std::memory_order_acquire) != 0) {
        return false;
    }
    return !m_waitsForClose || m_state->closed.load(std::memory_order_acquire);
}

bool JobHandle::WaitUntil(std::chrono::steady_clock::time_point deadline) const
{
    if (!m_state)
        return true;
    std::unique_lock lock(m_state->completionMutex);
    return m_state->completionCv.wait_until(lock, deadline, [this] { return IsComplete(); });
}

bool JobHandle::Cancel() noexcept
{
    if (!m_state || IsComplete()) {
        return false;
    }
    m_state->cancelRequested.store(true, std::memory_order_release);
    NotifyState(m_state);
    return true;
}

JobCompletionEvent::JobCompletionEvent(JobDomain domain)
    : m_domain(domain), m_state(std::make_shared<JobHandle::State>(1))
{
}

bool JobCompletionEvent::IsComplete() const noexcept
{
    return m_state->remaining.load(std::memory_order_acquire) == 0;
}

void JobCompletionEvent::Complete()
{
    if (m_state->remaining.exchange(0, std::memory_order_acq_rel) == 0)
        throw std::logic_error("completion event completed twice");
    NotifyState(m_state);
}

bool JobCompletionEvent::WaitUntil(std::chrono::steady_clock::time_point deadline) const
{
    std::unique_lock lock(m_state->completionMutex);
    if (deadline == std::chrono::steady_clock::time_point::max()) {
        m_state->completionCv.wait(lock, [this] { return IsComplete(); });
        return true;
    }
    return m_state->completionCv.wait_until(lock, deadline, [this] { return IsComplete(); });
}

TaskGroup::TaskGroup(JobDomain domain, JobPriority priority)
    : m_state(std::make_shared<JobHandle::State>(0, true)), m_domain(domain), m_priority(priority)
{
}

TaskGroup::~TaskGroup()
{
    Close();
}

TaskGroup::TaskGroup(TaskGroup &&other) noexcept
{
    std::lock_guard<std::mutex> lock(other.m_mutex);
    m_state = std::move(other.m_state);
    m_domain = other.m_domain;
    m_priority = other.m_priority;
}

TaskGroup &TaskGroup::operator=(TaskGroup &&other) noexcept
{
    if (this == &other) {
        return *this;
    }
    std::scoped_lock lock(m_mutex, other.m_mutex);
    if (m_state) {
        m_state->closed.store(true, std::memory_order_release);
        NotifyState(m_state);
    }
    m_state = std::move(other.m_state);
    m_domain = other.m_domain;
    m_priority = other.m_priority;
    return *this;
}

void TaskGroup::Close() noexcept
{
    if (!m_state) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_state->closed.store(true, std::memory_order_release);
    NotifyState(m_state);
}

bool TaskGroup::IsClosed() const noexcept
{
    return !m_state || m_state->closed.load(std::memory_order_acquire);
}

bool TaskGroup::IsComplete() const noexcept
{
    return !m_state || (IsClosed() && m_state->remaining.load(std::memory_order_acquire) == 0);
}

bool TaskGroup::IsCancellationRequested() const noexcept
{
    return m_state && m_state->cancelRequested.load(std::memory_order_acquire);
}

bool TaskGroup::Cancel() noexcept
{
    if (!m_state || IsComplete()) {
        return false;
    }
    m_state->cancelRequested.store(true, std::memory_order_release);
    NotifyState(m_state);
    return true;
}

JobFence TaskGroup::Fence() const
{
    return JobFence(m_state, true);
}

void JobSystem::Initialize(uint32_t workerCount)
{
    std::lock_guard<std::mutex> guard(g_singletonMutex);
    if (g_instance.load(std::memory_order_acquire) != nullptr) {
        throw std::logic_error("JobSystem::Initialize called twice");
    }

    auto *instance = new JobSystem();
    instance->m_state.store(State::Running, std::memory_order_release);
    try {
        const uint32_t resolved = ResolveWorkerCount(workerCount);
        instance->m_shards.reserve(resolved);
        for (uint32_t i = 0; i < resolved; ++i) {
            instance->m_shards.push_back(std::make_unique<WorkerShard>());
        }
        instance->m_workers.reserve(resolved);
        for (uint32_t i = 0; i < resolved; ++i) {
            instance->m_workers.emplace_back([instance, i] { instance->WorkerLoop(i); });
        }
    } catch (...) {
        delete instance;
        throw;
    }
    g_instance.store(instance, std::memory_order_release);
}

void JobSystem::InitializeInline()
{
    std::lock_guard<std::mutex> guard(g_singletonMutex);
    if (g_instance.load(std::memory_order_acquire) != nullptr) {
        throw std::logic_error("JobSystem::InitializeInline called twice");
    }

    auto *instance = new JobSystem();
    instance->m_inline = true;
    instance->m_shards.push_back(std::make_unique<WorkerShard>());
    instance->m_state.store(State::Running, std::memory_order_release);
    g_instance.store(instance, std::memory_order_release);
}

void JobSystem::Shutdown()
{
    JobSystem *toDestroy = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_singletonMutex);
        if (s_currentContext && s_currentContext->system == g_instance.load(std::memory_order_acquire))
            throw std::logic_error("JobSystem cannot shut down from one of its executing jobs");
        toDestroy = g_instance.exchange(nullptr, std::memory_order_acq_rel);
    }

    if (toDestroy == nullptr) {
        return;
    }

    toDestroy->StopAndJoin();
    delete toDestroy;
}

JobSystem &JobSystem::Get()
{
    auto *instance = g_instance.load(std::memory_order_acquire);
    if (instance == nullptr) {
        throw std::logic_error("JobSystem::Get called outside its lifetime");
    }
    return *instance;
}

bool JobSystem::IsAvailable() noexcept
{
    return g_instance.load(std::memory_order_acquire) != nullptr;
}

JobSystem::ExternalWork::ExternalWork(ExternalWork &&other) noexcept : m_system(std::exchange(other.m_system, nullptr))
{
}

JobSystem::ExternalWork::~ExternalWork()
{
    if (m_system) {
        {
            std::lock_guard lock(m_system->m_wakeMutex);
            --m_system->m_externalWork;
        }
        m_system->m_wakeCv.notify_all();
    }
}

JobHandle JobSystem::ExternalWork::Schedule(JobFn job, JobDomain domain, JobPriority priority,
                                            JobAffinity affinity) const
{
    return m_system->Schedule(std::move(job), domain, priority, affinity);
}

JobSystem::ExternalWork JobSystem::RetainExternalWork()
{
    std::lock_guard lock(m_wakeMutex);
    if (!m_accepting.load(std::memory_order_acquire))
        throw std::runtime_error("JobSystem is shutting down");
    ++m_externalWork;
    return ExternalWork(*this);
}

JobSystem::~JobSystem()
{
    StopAndJoin();
}

TaskGroup JobSystem::CreateTaskGroup(JobDomain domain, JobPriority priority) const
{
    return TaskGroup(domain, priority);
}

JobSystem::ProfilerState *JobSystem::ProfilerForDomain(JobDomain domain)
{
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount)
        return &m_fastDomainProfilers[key];
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    auto &entry = m_domainProfilers[key];
    if (!entry) {
        entry = std::make_unique<ProfilerState>();
    }
    return entry.get();
}

void JobSystem::NotifyWake(uint32_t wakeCount) noexcept
{
    m_wakeEpoch.fetch_add(1, std::memory_order_seq_cst);
    if (m_sleepingWorkers.load(std::memory_order_seq_cst) == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_wakeMutex);
    }
    if (wakeCount == 1) {
        m_wakeCv.notify_one();
    } else {
        m_wakeCv.notify_all();
    }
}

JobHandle JobSystem::Schedule(JobFn job, JobDomain domain, JobPriority priority, JobAffinity affinity)
{
    return ScheduleInternal(std::move(job), domain, priority, nullptr, affinity);
}

JobHandle JobSystem::Schedule(TaskGroup &group, JobFn job)
{
    return Schedule(group, std::move(job), group.GetPriority());
}

JobHandle JobSystem::Schedule(TaskGroup &group, JobFn job, JobPriority priority)
{
    if (!job) {
        throw std::invalid_argument("JobSystem::Schedule requires a callable");
    }
    std::lock_guard<std::mutex> groupLock(group.m_mutex);
    if (!group.m_state || group.m_state->closed.load(std::memory_order_acquire)) {
        throw std::logic_error("JobSystem::Schedule cannot add work to a closed TaskGroup");
    }
    group.m_state->remaining.fetch_add(1, std::memory_order_acq_rel);
    try {
        return ScheduleInternal(std::move(job), group.m_domain, priority, group.m_state);
    } catch (...) {
        CompleteState(group.m_state);
        throw;
    }
}

void JobSystem::ScheduleDetached(TaskGroup &group, JobFn job)
{
    if (!job) {
        throw std::invalid_argument("JobSystem::ScheduleDetached requires a callable");
    }
    const JobPriority priority = group.GetPriority();
    const JobDomain domain = group.m_domain;
    std::shared_ptr<JobHandle::State> groupState;
    {
        std::lock_guard<std::mutex> groupLock(group.m_mutex);
        if (!group.m_state || group.m_state->closed.load(std::memory_order_acquire)) {
            throw std::logic_error("JobSystem::ScheduleDetached cannot add work to a closed TaskGroup");
        }
        group.m_state->remaining.fetch_add(1, std::memory_order_acq_rel);
        groupState = group.m_state;
    }

    const size_t shardCount = m_shards.size();
    const size_t shardIndex =
        (s_workerSystem == this && s_workerIndex >= 0 && static_cast<size_t>(s_workerIndex) < shardCount)
            ? static_cast<size_t>(s_workerIndex)
            : (m_nextSubmitShard.fetch_add(1, std::memory_order_relaxed) % shardCount);
    auto &shard = *m_shards[shardIndex];
    auto *taskProfiler = ProfilerForDomain(domain);
    Task task{std::move(job), nullptr, groupState, taskProfiler, domain, priority, 0, JobAffinity::AnyThread};

    {
        std::lock_guard<std::mutex> guard(shard.mutex);
        if (!m_accepting.load(std::memory_order_acquire)) {
            CompleteState(groupState);
            throw std::runtime_error("JobSystem is shutting down");
        }
        task.sequence = m_scheduleClock.fetch_add(1, std::memory_order_relaxed);
        shard.queues[PriorityIndex(task.priority)].push_back(std::move(task));
        shard.count.fetch_add(1, std::memory_order_release);
        m_totalQueued.fetch_add(1, std::memory_order_release);
        m_globalProfiler.submitted.fetch_add(1, std::memory_order_relaxed);
        m_globalProfiler.queued.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->submitted.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->queued.fetch_add(1, std::memory_order_relaxed);
    }

    NotifyWake(1);
}

JobHandle JobSystem::ScheduleInternal(JobFn job, JobDomain domain, JobPriority priority,
                                      std::shared_ptr<JobHandle::State> groupState, JobAffinity affinity)
{
    if (!job) {
        throw std::invalid_argument("JobSystem::Schedule requires a callable");
    }
    if (m_inline && affinity == JobAffinity::WorkerOnly) {
        throw std::runtime_error("WorkerOnly work requires a worker JobSystem");
    }

    const size_t shardCount = m_shards.size();
    const size_t shardIndex =
        (s_workerSystem == this && s_workerIndex >= 0 && static_cast<size_t>(s_workerIndex) < shardCount)
            ? static_cast<size_t>(s_workerIndex)
            : (m_nextSubmitShard.fetch_add(1, std::memory_order_relaxed) % shardCount);
    auto &shard = *m_shards[shardIndex];
    auto handleState = std::allocate_shared<JobHandle::State>(JobStateAllocator<JobHandle::State>{shard.statePool}, 1);
    auto *taskProfiler = ProfilerForDomain(domain);
    Task task{std::move(job), handleState, std::move(groupState), taskProfiler, domain, priority, 0, affinity};

    {
        std::lock_guard<std::mutex> guard(shard.mutex);
        if (!m_accepting.load(std::memory_order_acquire)) {
            throw std::runtime_error("JobSystem is shutting down");
        }
        task.sequence = m_scheduleClock.fetch_add(1, std::memory_order_relaxed);
        shard.queues[PriorityIndex(task.priority)].push_back(std::move(task));
        shard.count.fetch_add(1, std::memory_order_release);
        m_totalQueued.fetch_add(1, std::memory_order_release);
        m_globalProfiler.submitted.fetch_add(1, std::memory_order_relaxed);
        m_globalProfiler.queued.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->submitted.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->queued.fetch_add(1, std::memory_order_relaxed);
    }

    NotifyWake(1);
    return JobHandle(std::move(handleState));
}

JobHandle JobSystem::ScheduleBatch(uint32_t count, std::function<JobFn(uint32_t index)> factory, JobDomain domain,
                                   JobPriority priority)
{
    return ScheduleBatchInternal(count, std::move(factory), domain, priority, nullptr, nullptr);
}

JobHandle JobSystem::ScheduleBatch(TaskGroup &group, uint32_t count, std::function<JobFn(uint32_t index)> factory)
{
    return ScheduleBatch(group, count, std::move(factory), group.GetPriority());
}

JobHandle JobSystem::ScheduleBatch(TaskGroup &group, uint32_t count, std::function<JobFn(uint32_t index)> factory,
                                   JobPriority priority)
{
    return ScheduleBatchInternal(count, std::move(factory), group.GetDomain(), priority, group.m_state, &group.m_mutex);
}

void JobSystem::ScheduleBatchDetached(TaskGroup &group, uint32_t count, std::function<JobFn(uint32_t index)> factory)
{
    if (count == 0) {
        return;
    }
    if (!factory) {
        throw std::invalid_argument("JobSystem::ScheduleBatchDetached requires a factory");
    }

    std::vector<JobFn> jobs;
    jobs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto job = factory(i);
        if (!job) {
            throw std::invalid_argument("JobSystem::ScheduleBatchDetached factory returned an empty job");
        }
        jobs.push_back(std::move(job));
    }

    const JobDomain domain = group.GetDomain();
    const JobPriority priority = group.GetPriority();
    std::shared_ptr<JobHandle::State> groupState;
    {
        std::lock_guard<std::mutex> groupLock(group.m_mutex);
        if (!group.m_state || group.m_state->closed.load(std::memory_order_acquire)) {
            throw std::logic_error("JobSystem::ScheduleBatchDetached cannot add work to a closed TaskGroup");
        }
        if (!m_accepting.load(std::memory_order_acquire)) {
            throw std::runtime_error("JobSystem is shutting down");
        }
        group.m_state->remaining.fetch_add(count, std::memory_order_acq_rel);
        groupState = group.m_state;
    }

    const size_t shardCount = m_shards.size();
    const uint32_t baseShard = m_nextSubmitShard.fetch_add(count, std::memory_order_relaxed);
    auto *profiler = ProfilerForDomain(domain);
    const size_t pIdx = PriorityIndex(priority);
    const uint64_t baseSeq = m_scheduleClock.fetch_add(count, std::memory_order_relaxed);

    m_globalProfiler.submitted.fetch_add(count, std::memory_order_relaxed);
    m_globalProfiler.queued.fetch_add(count, std::memory_order_relaxed);
    profiler->submitted.fetch_add(count, std::memory_order_relaxed);
    profiler->queued.fetch_add(count, std::memory_order_relaxed);

    const size_t touchedShards = std::min<size_t>(shardCount, count);
    for (size_t s = 0; s < touchedShards; ++s) {
        const size_t shardIdx = (baseShard + s) % shardCount;
        auto &shard = *m_shards[shardIdx];
        std::lock_guard<std::mutex> guard(shard.mutex);
        if (!m_accepting.load(std::memory_order_acquire)) {
            uint32_t remainingItems = 0;
            for (size_t rem = s; rem < touchedShards; ++rem) {
                for (uint32_t idx = static_cast<uint32_t>(rem); idx < count; idx += static_cast<uint32_t>(shardCount)) {
                    ++remainingItems;
                }
            }
            m_globalProfiler.submitted.fetch_sub(remainingItems, std::memory_order_relaxed);
            m_globalProfiler.queued.fetch_sub(remainingItems, std::memory_order_relaxed);
            profiler->submitted.fetch_sub(remainingItems, std::memory_order_relaxed);
            profiler->queued.fetch_sub(remainingItems, std::memory_order_relaxed);
            for (uint32_t r = 0; r < remainingItems; ++r) {
                CompleteState(groupState);
            }
            throw std::runtime_error("JobSystem is shutting down");
        }
        auto &queue = shard.queues[pIdx];
        size_t addedToShard = 0;
        for (uint32_t idx = static_cast<uint32_t>(s); idx < count; idx += static_cast<uint32_t>(shardCount)) {
            queue.push_back(Task{std::move(jobs[idx]), nullptr, groupState, profiler, domain, priority, baseSeq + idx});
            ++addedToShard;
        }
        shard.count.fetch_add(addedToShard, std::memory_order_release);
        m_totalQueued.fetch_add(addedToShard, std::memory_order_release);
    }

    NotifyWake(count);
}

JobHandle JobSystem::ScheduleBatchInternal(uint32_t count, std::function<JobFn(uint32_t index)> factory,
                                           JobDomain domain, JobPriority priority,
                                           std::shared_ptr<JobHandle::State> groupState, std::mutex *groupMutex)
{
    if (count == 0) {
        return JobHandle();
    }
    if (!factory) {
        throw std::invalid_argument("JobSystem::ScheduleBatch requires a factory");
    }

    std::vector<JobFn> jobs;
    jobs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto job = factory(i);
        if (!job) {
            throw std::invalid_argument("JobSystem::ScheduleBatch factory returned an empty job");
        }
        jobs.push_back(std::move(job));
    }

    std::unique_lock<std::mutex> groupLock;
    if (groupMutex != nullptr) {
        groupLock = std::unique_lock<std::mutex>(*groupMutex);
        if (!groupState || groupState->closed.load(std::memory_order_acquire)) {
            throw std::logic_error("JobSystem::ScheduleBatch cannot add work to a closed TaskGroup");
        }
    }

    if (!m_accepting.load(std::memory_order_acquire)) {
        throw std::runtime_error("JobSystem is shutting down");
    }

    const size_t shardCount = m_shards.size();
    const uint32_t baseShard = m_nextSubmitShard.fetch_add(count, std::memory_order_relaxed);
    auto state = std::allocate_shared<JobHandle::State>(
        JobStateAllocator<JobHandle::State>{m_shards[baseShard % shardCount]->statePool}, count);
    auto profiler = ProfilerForDomain(domain);
    if (groupState) {
        groupState->remaining.fetch_add(count, std::memory_order_acq_rel);
    }

    const size_t pIdx = PriorityIndex(priority);
    const uint64_t baseSeq = m_scheduleClock.fetch_add(count, std::memory_order_relaxed);

    m_globalProfiler.submitted.fetch_add(count, std::memory_order_relaxed);
    m_globalProfiler.queued.fetch_add(count, std::memory_order_relaxed);
    profiler->submitted.fetch_add(count, std::memory_order_relaxed);
    profiler->queued.fetch_add(count, std::memory_order_relaxed);

    // Group batch items per destination shard so each shard mutex is acquired at most once.
    const size_t touchedShards = std::min<size_t>(shardCount, count);
    for (size_t s = 0; s < touchedShards; ++s) {
        const size_t shardIdx = (baseShard + s) % shardCount;
        auto &shard = *m_shards[shardIdx];
        std::lock_guard<std::mutex> guard(shard.mutex);
        if (!m_accepting.load(std::memory_order_acquire)) {
            // Roll back unsubmitted items if shutdown races with the batch.
            uint32_t remainingItems = 0;
            for (size_t rem = s; rem < touchedShards; ++rem) {
                for (uint32_t idx = static_cast<uint32_t>(rem); idx < count; idx += static_cast<uint32_t>(shardCount)) {
                    ++remainingItems;
                }
            }
            m_globalProfiler.submitted.fetch_sub(remainingItems, std::memory_order_relaxed);
            m_globalProfiler.queued.fetch_sub(remainingItems, std::memory_order_relaxed);
            profiler->submitted.fetch_sub(remainingItems, std::memory_order_relaxed);
            profiler->queued.fetch_sub(remainingItems, std::memory_order_relaxed);
            for (uint32_t r = 0; r < remainingItems; ++r) {
                CompleteState(state);
                if (groupState) {
                    CompleteState(groupState);
                }
            }
            throw std::runtime_error("JobSystem is shutting down");
        }
        auto &queue = shard.queues[pIdx];
        size_t addedToShard = 0;
        for (uint32_t idx = static_cast<uint32_t>(s); idx < count; idx += static_cast<uint32_t>(shardCount)) {
            queue.push_back(Task{std::move(jobs[idx]), state, groupState, profiler, domain, priority, baseSeq + idx});
            ++addedToShard;
        }
        shard.count.fetch_add(addedToShard, std::memory_order_release);
        m_totalQueued.fetch_add(addedToShard, std::memory_order_release);
    }

    NotifyWake(count);
    return JobHandle(std::move(state));
}

void JobSystem::ParallelFor(uint32_t count, std::function<void(uint32_t index)> body, JobDomain domain,
                            JobPriority priority)
{
    if (count == 0) {
        return;
    }
    if (!body) {
        throw std::invalid_argument("JobSystem::ParallelFor requires a callable");
    }

    uint32_t concurrency = m_inline ? 1u : (GetWorkerCount() + 1u);
    const uint32_t domainLimit = GetDomainConcurrency(domain);
    if (domainLimit != 0) {
        concurrency = std::min(concurrency, domainLimit);
    }
    const uint32_t taskCount = std::min(count, std::max(1u, concurrency));

    struct SharedLoopState
    {
        explicit SharedLoopState(std::function<void(uint32_t)> &&fn) : body(std::move(fn))
        {
        }
        std::atomic<uint32_t> nextIndex{0};
        std::atomic<bool> stop{false};
        std::function<void(uint32_t)> body;
    };
    auto state = std::make_shared<SharedLoopState>(std::move(body));

    auto workerFn = [state, count]() {
        for (;;) {
            if (state->stop.load(std::memory_order_acquire)) {
                return;
            }
            if (const auto *ctx = s_currentContext) {
                const bool cancelled =
                    (ctx->state && ctx->state->cancelRequested.load(std::memory_order_acquire)) ||
                    (ctx->groupState && ctx->groupState->cancelRequested.load(std::memory_order_acquire));
                if (cancelled) {
                    if (ctx->state) {
                        ctx->state->cancelRequested.store(true, std::memory_order_release);
                    }
                    return;
                }
            }
            const uint32_t index = state->nextIndex.fetch_add(1u, std::memory_order_relaxed);
            if (index >= count) {
                return;
            }
            try {
                state->body(index);
            } catch (...) {
                state->stop.store(true, std::memory_order_release);
                throw;
            }
        }
    };

    auto handle = ScheduleBatch(taskCount, [&workerFn](uint32_t) -> JobFn { return workerFn; }, domain, priority);
    Wait(handle);
}

void JobSystem::ParallelForChunks(uint32_t count, uint32_t chunkSize,
                                  std::function<void(uint32_t begin, uint32_t end)> body, JobDomain domain,
                                  JobPriority priority)
{
    if (count == 0) {
        return;
    }
    if (chunkSize == 0 || !body) {
        throw std::invalid_argument("JobSystem::ParallelForChunks requires a positive chunk size and callable");
    }

    const uint32_t chunkCount = 1u + ((count - 1u) / chunkSize);
    uint32_t concurrency = m_inline ? 1u : (GetWorkerCount() + 1u);
    const uint32_t domainLimit = GetDomainConcurrency(domain);
    if (domainLimit != 0) {
        concurrency = std::min(concurrency, domainLimit);
    }
    const uint32_t taskCount = std::min(chunkCount, std::max(1u, concurrency));

    struct SharedChunkState
    {
        explicit SharedChunkState(std::function<void(uint32_t, uint32_t)> &&fn) : body(std::move(fn))
        {
        }
        std::atomic<uint32_t> nextChunk{0};
        std::atomic<bool> stop{false};
        std::function<void(uint32_t, uint32_t)> body;
    };
    auto state = std::make_shared<SharedChunkState>(std::move(body));

    auto workerFn = [state, count, chunkSize, chunkCount]() {
        for (;;) {
            if (state->stop.load(std::memory_order_acquire)) {
                return;
            }
            if (const auto *ctx = s_currentContext) {
                const bool cancelled =
                    (ctx->state && ctx->state->cancelRequested.load(std::memory_order_acquire)) ||
                    (ctx->groupState && ctx->groupState->cancelRequested.load(std::memory_order_acquire));
                if (cancelled) {
                    if (ctx->state) {
                        ctx->state->cancelRequested.store(true, std::memory_order_release);
                    }
                    return;
                }
            }
            const uint32_t chunk = state->nextChunk.fetch_add(1u, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                return;
            }
            const uint32_t begin = chunk * chunkSize;
            const uint32_t end = begin + std::min(chunkSize, count - begin);
            try {
                state->body(begin, end);
            } catch (...) {
                state->stop.store(true, std::memory_order_release);
                throw;
            }
        }
    };

    auto handle = ScheduleBatch(taskCount, [&workerFn](uint32_t) -> JobFn { return workerFn; }, domain, priority);
    Wait(handle);
}

void JobSystem::ParallelFor(TaskGroup &group, uint32_t count, std::function<void(uint32_t index)> body)
{
    if (count == 0) {
        return;
    }
    if (!body) {
        throw std::invalid_argument("JobSystem::ParallelFor requires a callable");
    }

    uint32_t concurrency = m_inline ? 1u : (GetWorkerCount() + 1u);
    const uint32_t domainLimit = GetDomainConcurrency(group.GetDomain());
    if (domainLimit != 0) {
        concurrency = std::min(concurrency, domainLimit);
    }
    const uint32_t taskCount = std::min(count, std::max(1u, concurrency));

    struct SharedLoopState
    {
        explicit SharedLoopState(std::function<void(uint32_t)> &&fn) : body(std::move(fn))
        {
        }
        std::atomic<uint32_t> nextIndex{0};
        std::atomic<bool> stop{false};
        std::function<void(uint32_t)> body;
    };
    auto state = std::make_shared<SharedLoopState>(std::move(body));

    auto workerFn = [state, count]() {
        for (;;) {
            if (state->stop.load(std::memory_order_acquire)) {
                return;
            }
            if (const auto *ctx = s_currentContext) {
                const bool cancelled =
                    (ctx->state && ctx->state->cancelRequested.load(std::memory_order_acquire)) ||
                    (ctx->groupState && ctx->groupState->cancelRequested.load(std::memory_order_acquire));
                if (cancelled) {
                    if (ctx->state) {
                        ctx->state->cancelRequested.store(true, std::memory_order_release);
                    }
                    return;
                }
            }
            const uint32_t index = state->nextIndex.fetch_add(1u, std::memory_order_relaxed);
            if (index >= count) {
                return;
            }
            try {
                state->body(index);
            } catch (...) {
                state->stop.store(true, std::memory_order_release);
                throw;
            }
        }
    };

    auto handle = ScheduleBatch(group, taskCount, [&workerFn](uint32_t) -> JobFn { return workerFn; });
    Wait(handle);
}

bool JobSystem::CanRunDomain(JobDomain domain) const noexcept
{
    if (m_limitedDomainCount.load(std::memory_order_acquire) == 0) {
        return true;
    }
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount) {
        const uint32_t limit = m_fastDomainLimits[key].load(std::memory_order_acquire);
        return limit == 0 || m_fastDomainActive[key].load(std::memory_order_acquire) < limit;
    }
    std::lock_guard<std::mutex> lock(m_domainMutex);
    const auto limitIt = m_customDomainLimits.find(key);
    if (limitIt == m_customDomainLimits.end() || limitIt->second == 0) {
        return true;
    }
    const auto activeIt = m_customDomainActive.find(key);
    return activeIt == m_customDomainActive.end() || activeIt->second < limitIt->second;
}

bool JobSystem::TryAcquirePermit(JobDomain domain) noexcept
{
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount) {
        const uint32_t limit = m_fastDomainLimits[key].load(std::memory_order_acquire);
        if (limit == 0) {
            m_fastDomainActive[key].fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        uint32_t current = m_fastDomainActive[key].load(std::memory_order_relaxed);
        while (current < limit) {
            if (m_fastDomainActive[key].compare_exchange_weak(current, current + 1, std::memory_order_acq_rel,
                                                              std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }
    std::lock_guard<std::mutex> lock(m_domainMutex);
    const auto limitIt = m_customDomainLimits.find(key);
    auto &active = m_customDomainActive[key];
    if (limitIt != m_customDomainLimits.end() && limitIt->second != 0 && active >= limitIt->second) {
        return false;
    }
    ++active;
    return true;
}

void JobSystem::AcquirePermitBlocking(JobDomain domain)
{
    if (TryAcquirePermit(domain)) {
        return;
    }
    std::unique_lock<std::mutex> lock(m_domainMutex);
    m_permitCv.wait(lock, [this, domain] {
        return TryAcquirePermit(domain) || m_state.load(std::memory_order_acquire) == State::Stopped;
    });
}

void JobSystem::ReleasePermit(JobDomain domain, uint32_t count) noexcept
{
    const uint16_t key = DomainKey(domain);
    bool limited = false;
    if (key < kFastDomainCount) {
        m_fastDomainActive[key].fetch_sub(count, std::memory_order_acq_rel);
        limited = m_fastDomainLimits[key].load(std::memory_order_acquire) != 0;
        if (limited) {
            std::lock_guard<std::mutex> lock(m_domainMutex);
        }
    } else {
        std::lock_guard<std::mutex> lock(m_domainMutex);
        const auto it = m_customDomainActive.find(key);
        if (it != m_customDomainActive.end()) {
            if (it->second > count) {
                it->second -= count;
            } else {
                m_customDomainActive.erase(it);
            }
        }
        limited = m_customDomainLimits.find(key) != m_customDomainLimits.end();
    }
    if (limited) {
        m_permitCv.notify_all();
        NotifyWake(count);
    }
}

bool JobSystem::TryPopFromShard(WorkerShard &shard, bool worker, const std::function<bool(const Task &)> &allowed,
                                const JobHandle::State *onlyState, bool &hasDomainBlocked,
                                ProfilerState *&blockedProfiler, Task &outTask)
{
    const bool fastPath = !allowed && !onlyState && m_limitedDomainCount.load(std::memory_order_acquire) == 0;
    const uint64_t nowSeq = m_scheduleClock.load(std::memory_order_relaxed);

    for (;;) {
        int bestScore = std::numeric_limits<int>::min();
        uint64_t bestSequence = std::numeric_limits<uint64_t>::max();
        size_t bestQueue = 0;
        size_t bestIndex = 0;
        bool found = false;

        for (size_t queueIndex = 0; queueIndex < shard.queues.size(); ++queueIndex) {
            const auto &queue = shard.queues[queueIndex];
            if (queue.empty()) {
                continue;
            }
            const size_t candidateCount = (fastPath && worker) ? 1u : queue.size();
            for (size_t index = 0; index < candidateCount; ++index) {
                const Task &candidate = queue[index];
                if (candidate.affinity == JobAffinity::WorkerOnly && !worker) {
                    continue;
                }
                if (onlyState && candidate.state.get() != onlyState && candidate.groupState.get() != onlyState) {
                    continue;
                }
                if (allowed && !allowed(candidate)) {
                    continue;
                }
                if (!CanRunDomain(candidate.domain)) {
                    hasDomainBlocked = true;
                    if (!blockedProfiler) {
                        blockedProfiler = candidate.profiler;
                    }
                    continue;
                }

                const uint64_t age = nowSeq > candidate.sequence ? nowSeq - candidate.sequence : 0;
                const int basePriority = static_cast<int>(candidate.priority);
                const int effectivePriority = std::min(3, basePriority + static_cast<int>(age / 32u));
                if (!found || effectivePriority > bestScore ||
                    (effectivePriority == bestScore && candidate.sequence < bestSequence)) {
                    found = true;
                    bestScore = effectivePriority;
                    bestSequence = candidate.sequence;
                    bestQueue = queueIndex;
                    bestIndex = index;
                }
                break;
            }
        }

        if (!found) {
            return false;
        }

        auto &queue = shard.queues[bestQueue];
        if (!TryAcquirePermit(queue[bestIndex].domain)) {
            hasDomainBlocked = true;
            if (!blockedProfiler) {
                blockedProfiler = queue[bestIndex].profiler;
            }
            // Retry scan in case another unrestricted domain in this shard is runnable.
            if (fastPath) {
                return false;
            }
            continue;
        }

        outTask = std::move(queue[bestIndex]);
        if (bestIndex == 0) {
            queue.pop_front();
        } else {
            queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(bestIndex));
        }
        shard.count.fetch_sub(1, std::memory_order_release);
        m_totalQueued.fetch_sub(1, std::memory_order_release);
        m_scheduleClock.fetch_add(1, std::memory_order_relaxed);
        outTask.profiler->queued.fetch_sub(1, std::memory_order_relaxed);
        m_globalProfiler.queued.fetch_sub(1, std::memory_order_relaxed);
        return true;
    }
}

bool JobSystem::DequeueTask(Task &task, const std::function<bool(const Task &)> &allowed,
                            const JobHandle::State *onlyState)
{
    if (m_totalQueued.load(std::memory_order_acquire) == 0) {
        return false;
    }

    const size_t shardCount = m_shards.size();
    const bool worker = s_workerSystem == this;
    const size_t startShard = (worker && s_workerIndex >= 0 && static_cast<size_t>(s_workerIndex) < shardCount)
                                  ? static_cast<size_t>(s_workerIndex)
                                  : (m_nextSubmitShard.load(std::memory_order_relaxed) % shardCount);

    bool hasDomainBlocked = false;
    ProfilerState *blockedProfiler = nullptr;
    bool skippedContendedShard = false;

    // Lock the worker's shard and try other shards without blocking.
    for (size_t offset = 0; offset < shardCount; ++offset) {
        auto &shard = *m_shards[(startShard + offset) % shardCount];
        if (shard.count.load(std::memory_order_acquire) == 0) {
            continue;
        }
        if (offset == 0) {
            std::lock_guard<std::mutex> guard(shard.mutex);
            if (shard.count.load(std::memory_order_relaxed) != 0 &&
                TryPopFromShard(shard, worker, allowed, onlyState, hasDomainBlocked, blockedProfiler, task)) {
                return true;
            }
        } else {
            std::unique_lock<std::mutex> tryGuard(shard.mutex, std::try_to_lock);
            if (!tryGuard.owns_lock()) {
                skippedContendedShard = true;
                continue;
            }
            if (shard.count.load(std::memory_order_relaxed) != 0 &&
                TryPopFromShard(shard, worker, allowed, onlyState, hasDomainBlocked, blockedProfiler, task)) {
                return true;
            }
        }
    }

    // Pass 2: only if a non-empty shard was contended during try_lock, inspect it under lock.
    if (skippedContendedShard) {
        for (size_t offset = 1; offset < shardCount; ++offset) {
            auto &shard = *m_shards[(startShard + offset) % shardCount];
            if (shard.count.load(std::memory_order_acquire) == 0) {
                continue;
            }
            std::lock_guard<std::mutex> guard(shard.mutex);
            if (shard.count.load(std::memory_order_relaxed) != 0 &&
                TryPopFromShard(shard, worker, allowed, onlyState, hasDomainBlocked, blockedProfiler, task)) {
                return true;
            }
        }
    }

    if (hasDomainBlocked) {
        m_globalProfiler.blocked.fetch_add(1, std::memory_order_relaxed);
        if (blockedProfiler) {
            blockedProfiler->blocked.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return false;
}

bool JobSystem::TryRunOne()
{
    Task task;
    if (!DequeueTask(task, {}, nullptr)) {
        return false;
    }
    Execute(std::move(task), false);
    return true;
}

bool JobSystem::TryRunOneForWait(const JobHandle &handle, WaitPolicy policy)
{
    Task task;
    if (policy == WaitPolicy::HelpDependency) {
        if (!DequeueTask(task, {}, handle.m_state.get())) {
            return false;
        }
        Execute(std::move(task), true);
        return true;
    }
    auto allowed = [this, &handle](const Task &candidate) {
        if (candidate.state == handle.m_state || candidate.groupState == handle.m_state) {
            return true;
        }
        auto *context = s_currentContext;
        if (context == nullptr || context->system != this) {
            return true;
        }
        if (context->groupState &&
            (candidate.state == context->groupState || candidate.groupState == context->groupState)) {
            return true;
        }
        return candidate.domain == context->domain;
    };
    if (!DequeueTask(task, allowed, nullptr)) {
        return false;
    }
    Execute(std::move(task), true);
    return true;
}

bool JobSystem::SuspendCurrentPermit()
{
    auto *context = s_currentContext;
    if (context == nullptr || context->system != this || !context->ownsPermit) {
        return false;
    }
    context->ownsPermit = false;
    ReleasePermit(context->domain);
    return true;
}

void JobSystem::ResumeCurrentPermit()
{
    auto *context = s_currentContext;
    if (context == nullptr || context->system != this || context->ownsPermit) {
        return;
    }
    AcquirePermitBlocking(context->domain);
    if (m_state.load(std::memory_order_acquire) != State::Stopped) {
        context->ownsPermit = true;
    }
}

bool JobSystem::WaitSatisfied(const JobHandle &handle) const
{
    if (!handle.IsValid()) {
        return true;
    }
    const auto state = handle.m_state;
    if (state->remaining.load(std::memory_order_acquire) == 0 &&
        (!handle.m_waitsForClose || state->closed.load(std::memory_order_acquire))) {
        return true;
    }

    auto *context = s_currentContext;
    if (context != nullptr && context->system == this && (context->state == state || context->groupState == state)) {
        return (!handle.m_waitsForClose || state->closed.load(std::memory_order_acquire)) &&
               state->remaining.load(std::memory_order_acquire) <= 1;
    }
    return false;
}

void JobSystem::PropagateFailureAndCancellation(const JobHandle &handle)
{
    if (!handle.m_state) {
        return;
    }
    std::exception_ptr failure;
    {
        std::lock_guard<std::mutex> lock(handle.m_state->completionMutex);
        failure = handle.m_state->failure;
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    if (handle.m_state->cancelRequested.load(std::memory_order_acquire)) {
        throw JobCancelled("job group was cancelled");
    }
}

void JobSystem::Wait(const JobHandle &handle)
{
    WaitForCompletion(handle, WaitPolicy::HelpEligible);
    PropagateFailureAndCancellation(handle);
}

void JobSystem::WaitDependency(const JobHandle &handle)
{
    WaitForCompletion(handle, WaitPolicy::HelpDependency);
    PropagateFailureAndCancellation(handle);
}

void JobSystem::WaitForCompletion(const JobHandle &handle, WaitPolicy policy)
{
    if (!handle.IsValid()) {
        return;
    }

    const bool suspended = SuspendCurrentPermit();
    while (!WaitSatisfied(handle)) {
        if (policy == WaitPolicy::Passive) {
            std::unique_lock<std::mutex> lock(handle.m_state->completionMutex);
            handle.m_state->completionCv.wait(lock, [this, &handle] { return WaitSatisfied(handle); });
        } else if (!TryRunOneForWait(handle, policy)) {
            std::unique_lock<std::mutex> lock(handle.m_state->completionMutex);
            handle.m_state->completionCv.wait_for(lock, std::chrono::microseconds(250),
                                                  [this, &handle] { return WaitSatisfied(handle); });
        }
    }
    if (suspended) {
        ResumeCurrentPermit();
    }
}

void JobSystem::Wait(TaskGroup &group)
{
    group.Close();
    Wait(group.Fence());
}

void JobSystem::WaitPassive(const JobHandle &handle)
{
    WaitPassiveCompletion(handle);
    PropagateFailureAndCancellation(handle);
}

void JobSystem::WaitPassiveCompletion(const JobHandle &handle)
{
    WaitForCompletion(handle, m_inline ? WaitPolicy::HelpEligible : WaitPolicy::Passive);
}

bool JobSystem::AwaitCompletion(const JobCompletionEvent &event, std::chrono::steady_clock::time_point deadline)
{
    const bool suspended = SuspendCurrentPermit();
    try {
        if (s_workerSystem != this && !m_inline) {
            event.WaitUntil(deadline);
        } else {
            while (!event.IsComplete() && std::chrono::steady_clock::now() < deadline) {
                Task task;
                if (DequeueTask(task, [&event](const Task &candidate) { return candidate.domain == event.m_domain; }))
                    Execute(std::move(task), true);
                else
                    event.WaitUntil(
                        std::min(deadline, std::chrono::steady_clock::now() + std::chrono::microseconds(250)));
            }
        }
    } catch (...) {
        if (suspended)
            ResumeCurrentPermit();
        throw;
    }
    if (suspended)
        ResumeCurrentPermit();
    return event.IsComplete();
}

void JobSystem::WaitPassive(TaskGroup &group)
{
    group.Close();
    WaitPassive(group.Fence());
}

void JobSystem::SetDomainConcurrency(JobDomain domain, uint32_t maxConcurrency)
{
    const uint16_t key = DomainKey(domain);
    {
        std::lock_guard<std::mutex> lock(m_domainMutex);
        if (key < kFastDomainCount) {
            const uint32_t previous = m_fastDomainLimits[key].exchange(maxConcurrency, std::memory_order_acq_rel);
            if (previous == 0 && maxConcurrency != 0) {
                m_limitedDomainCount.fetch_add(1, std::memory_order_release);
            } else if (previous != 0 && maxConcurrency == 0) {
                m_limitedDomainCount.fetch_sub(1, std::memory_order_release);
            }
        } else {
            const bool hadLimit = m_customDomainLimits.find(key) != m_customDomainLimits.end();
            if (maxConcurrency == 0) {
                if (hadLimit) {
                    m_customDomainLimits.erase(key);
                    m_limitedDomainCount.fetch_sub(1, std::memory_order_release);
                }
            } else {
                m_customDomainLimits[key] = maxConcurrency;
                if (!hadLimit) {
                    m_limitedDomainCount.fetch_add(1, std::memory_order_release);
                }
            }
        }
    }
    m_permitCv.notify_all();
    NotifyWake(UINT32_MAX);
}

uint32_t JobSystem::GetDomainConcurrency(JobDomain domain) const
{
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount) {
        return m_fastDomainLimits[key].load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lock(m_domainMutex);
    const auto it = m_customDomainLimits.find(key);
    return it == m_customDomainLimits.end() ? 0u : it->second;
}

uint32_t JobSystem::GetDomainActiveCount(JobDomain domain) const
{
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount) {
        return m_fastDomainActive[key].load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lock(m_domainMutex);
    const auto it = m_customDomainActive.find(key);
    return it == m_customDomainActive.end() ? 0u : it->second;
}

JobProfilerCounters JobSystem::Snapshot(const ProfilerState *state)
{
    JobProfilerCounters result;
    if (!state) {
        return result;
    }
    result.submitted = AtomicLoad(state->submitted);
    result.started = AtomicLoad(state->started);
    result.completed = AtomicLoad(state->completed);
    result.failed = AtomicLoad(state->failed);
    result.cancelled = AtomicLoad(state->cancelled);
    result.blocked = AtomicLoad(state->blocked);
    result.helped = AtomicLoad(state->helped);
    result.running = AtomicLoad(state->running);
    result.queued = AtomicLoad(state->queued);
    return result;
}

JobProfilerCounters JobSystem::GetProfilerCounters() const
{
    return Snapshot(&m_globalProfiler);
}

JobProfilerCounters JobSystem::GetProfilerCounters(JobDomain domain) const
{
    const uint16_t key = DomainKey(domain);
    if (key < kFastDomainCount)
        return Snapshot(&m_fastDomainProfilers[key]);
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    const auto it = m_domainProfilers.find(key);
    return it == m_domainProfilers.end() ? JobProfilerCounters{} : Snapshot(it->second.get());
}

void JobSystem::ResetProfilerCounters()
{
    auto reset = [](ProfilerState *state) {
        if (!state) {
            return;
        }
        state->submitted.store(0, std::memory_order_relaxed);
        state->started.store(0, std::memory_order_relaxed);
        state->completed.store(0, std::memory_order_relaxed);
        state->failed.store(0, std::memory_order_relaxed);
        state->cancelled.store(0, std::memory_order_relaxed);
        state->blocked.store(0, std::memory_order_relaxed);
        state->helped.store(0, std::memory_order_relaxed);
    };
    reset(&m_globalProfiler);
    for (auto &state : m_fastDomainProfilers)
        reset(&state);
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    for (const auto &entry : m_domainProfilers) {
        reset(entry.second.get());
    }
}

uint32_t JobSystem::RunPendingJobs(uint32_t maxJobs)
{
    uint32_t completed = 0;
    while ((maxJobs == 0 || completed < maxJobs) && TryRunOne())
        ++completed;
    return completed;
}

uint32_t JobSystem::RunPendingJobs(TaskGroup &group, uint32_t maxJobs)
{
    const auto fence = group.Fence();
    const bool suspended = SuspendCurrentPermit();
    uint32_t completed = 0;
    while ((maxJobs == 0 || completed < maxJobs) && TryRunOneForWait(fence, WaitPolicy::HelpDependency))
        ++completed;
    if (suspended)
        ResumeCurrentPermit();
    return completed;
}

void JobSystem::RunInDomain(JobDomain domain, const JobFn &job)
{
    auto *previous = s_currentContext;
    if (previous && previous->system == this && previous->domain == domain && previous->ownsPermit) {
        job();
        return;
    }
    const bool suspended = SuspendCurrentPermit();
    AcquirePermitBlocking(domain);
    const bool inherit = previous && previous->system == this;
    ExecutionContext context{this, domain, inherit ? previous->state : nullptr,
                             inherit ? previous->groupState : nullptr, true};
    s_currentContext = &context;
    const auto finish = [&] {
        if (context.ownsPermit)
            ReleasePermit(domain);
        s_currentContext = previous;
        if (suspended)
            ResumeCurrentPermit();
    };
    try {
        job();
    } catch (...) {
        finish();
        throw;
    }
    finish();
}

size_t JobSystem::GetQueuedTaskCount() const
{
    return m_totalQueued.load(std::memory_order_acquire);
}

void JobSystem::WorkerLoop(uint32_t workerIndex)
{
    s_workerSystem = this;
    s_workerIndex = static_cast<int32_t>(workerIndex);
    for (;;) {
        const uint64_t epochBeforeScan = m_wakeEpoch.load(std::memory_order_seq_cst);
        Task task;
        if (DequeueTask(task, {})) {
            Execute(std::move(task), false);
            continue;
        }

        std::unique_lock<std::mutex> wakeLock(m_wakeMutex);
        m_sleepingWorkers.fetch_add(1, std::memory_order_seq_cst);
        if (m_wakeEpoch.load(std::memory_order_seq_cst) != epochBeforeScan) {
            m_sleepingWorkers.fetch_sub(1, std::memory_order_relaxed);
            continue;
        }
        if (m_stopRequested.load(std::memory_order_seq_cst) && m_totalQueued.load(std::memory_order_acquire) == 0) {
            m_sleepingWorkers.fetch_sub(1, std::memory_order_relaxed);
            s_workerSystem = nullptr;
            s_workerIndex = -1;
            return;
        }
        // Wait for wakeEpoch to change when work is
        // submitted, a domain permit is returned, domain limits change, or StopAndJoin runs.
        m_wakeCv.wait(wakeLock, [this, epochBeforeScan] {
            return m_wakeEpoch.load(std::memory_order_acquire) != epochBeforeScan ||
                   m_stopRequested.load(std::memory_order_acquire);
        });
        m_sleepingWorkers.fetch_sub(1, std::memory_order_relaxed);
    }
}

void JobSystem::RecordFailure(const std::shared_ptr<JobHandle::State> &state, std::exception_ptr failure) noexcept
{
    if (!state || !failure) {
        return;
    }
    std::lock_guard<std::mutex> lock(state->completionMutex);
    if (!state->failure) {
        state->failure = std::move(failure);
    }
}

void JobSystem::CompleteState(const std::shared_ptr<JobHandle::State> &state) noexcept
{
    if (!state) {
        return;
    }
    if (state->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        NotifyState(state);
    }
}

void JobSystem::Execute(Task task, bool helped) noexcept
{
    m_activeTasks.fetch_add(1, std::memory_order_acq_rel);
    m_globalProfiler.started.fetch_add(1, std::memory_order_relaxed);
    m_globalProfiler.running.fetch_add(1, std::memory_order_relaxed);
    task.profiler->started.fetch_add(1, std::memory_order_relaxed);
    task.profiler->running.fetch_add(1, std::memory_order_relaxed);
    if (helped) {
        m_globalProfiler.helped.fetch_add(1, std::memory_order_relaxed);
        task.profiler->helped.fetch_add(1, std::memory_order_relaxed);
    }

    ExecutionContext context{this, task.domain, task.state, task.groupState, true};
    ExecutionContext *previous = s_currentContext;
    s_currentContext = &context;

    const bool cancelled = (task.state && task.state->cancelRequested.load(std::memory_order_acquire)) ||
                           (task.groupState && task.groupState->cancelRequested.load(std::memory_order_acquire));
    if (cancelled) {
        if (task.state) {
            task.state->cancelRequested.store(true, std::memory_order_release);
        }
        m_globalProfiler.cancelled.fetch_add(1, std::memory_order_relaxed);
        task.profiler->cancelled.fetch_add(1, std::memory_order_relaxed);
    } else {
        try {
            task.fn();
        } catch (...) {
            const auto failure = std::current_exception();
            RecordFailure(task.state, failure);
            RecordFailure(task.groupState, failure);
            m_globalProfiler.failed.fetch_add(1, std::memory_order_relaxed);
            task.profiler->failed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    task.fn = {};
    if (context.ownsPermit) {
        context.ownsPermit = false;
        ReleasePermit(task.domain);
    }
    m_activeTasks.fetch_sub(1, std::memory_order_acq_rel);
    m_globalProfiler.running.fetch_sub(1, std::memory_order_relaxed);
    task.profiler->running.fetch_sub(1, std::memory_order_relaxed);
    m_globalProfiler.completed.fetch_add(1, std::memory_order_relaxed);
    task.profiler->completed.fetch_add(1, std::memory_order_relaxed);
    CompleteState(task.state);
    CompleteState(task.groupState);
    s_currentContext = previous;
}

void JobSystem::StopAndJoin() noexcept
{
    State expected = State::Running;
    if (!m_state.compare_exchange_strong(expected, State::Draining, std::memory_order_acq_rel)) {
        return;
    }
    m_accepting.store(false, std::memory_order_seq_cst);
    m_stopRequested.store(true, std::memory_order_seq_cst);

    // Fence every shard mutex so any concurrent Schedule that entered before
    // m_accepting=false has published its task and m_totalQueued increment.
    for (const auto &shard : m_shards) {
        std::lock_guard<std::mutex> guard(shard->mutex);
    }
    {
        std::lock_guard<std::mutex> lock(m_wakeMutex);
        m_wakeEpoch.fetch_add(1, std::memory_order_seq_cst);
    }
    m_wakeCv.notify_all();
    m_permitCv.notify_all();

    if (m_inline) {
        while (TryRunOne()) {
        }
    }

    for (auto &worker : m_workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    m_workers.clear();
    {
        std::unique_lock lock(m_wakeMutex);
        m_wakeCv.wait(lock, [this] { return m_externalWork == 0; });
        m_state.store(State::Stopped, std::memory_order_release);
    }
    m_wakeCv.notify_all();
    m_permitCv.notify_all();
}

} // namespace infernux
