/**
 * @file JobSystem.cpp
 * @brief Implementation of the engine-wide worker pool.
 */

#include "JobSystem.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <limits>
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
        instance->m_workers.reserve(resolved);
        for (uint32_t i = 0; i < resolved; ++i)
            instance->m_workers.emplace_back([instance] { instance->WorkerLoop(); });
    } catch (...) {
        delete instance; // Join every successfully created worker before propagating failure.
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
        std::lock_guard lock(m_system->m_queueMutex);
        --m_system->m_externalWork;
        m_system->m_queueCv.notify_all();
    }
}

JobHandle JobSystem::ExternalWork::Schedule(JobFn job, JobDomain domain, JobPriority priority,
                                            JobAffinity affinity) const
{
    return m_system->Schedule(std::move(job), domain, priority, affinity);
}

JobSystem::ExternalWork JobSystem::RetainExternalWork()
{
    std::lock_guard lock(m_queueMutex);
    if (!m_accepting)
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

std::shared_ptr<JobSystem::ProfilerState> JobSystem::ProfilerForDomain(JobDomain domain)
{
    const uint16_t key = DomainKey(domain);
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    auto &entry = m_domainProfilers[key];
    if (!entry) {
        entry = std::make_shared<ProfilerState>();
    }
    return entry;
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

JobHandle JobSystem::ScheduleInternal(JobFn job, JobDomain domain, JobPriority priority,
                                      std::shared_ptr<JobHandle::State> groupState, JobAffinity affinity)
{
    if (!job) {
        throw std::invalid_argument("JobSystem::Schedule requires a callable");
    }
    if (m_inline && affinity == JobAffinity::WorkerOnly) {
        throw std::runtime_error("WorkerOnly work requires a worker JobSystem");
    }

    auto state = std::make_shared<JobHandle::State>(1);
    auto profiler = ProfilerForDomain(domain);
    Task task{std::move(job), std::move(state), std::move(groupState), std::move(profiler), domain, priority, 0,
              affinity};
    auto handleState = task.state;
    auto taskProfiler = task.profiler;

    {
        std::lock_guard<std::mutex> guard(m_queueMutex);
        if (!m_accepting) {
            throw std::runtime_error("JobSystem is shutting down");
        }
        task.sequence = m_nextSequence++;
        m_globalProfiler->submitted.fetch_add(1, std::memory_order_relaxed);
        m_globalProfiler->queued.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->submitted.fetch_add(1, std::memory_order_relaxed);
        taskProfiler->queued.fetch_add(1, std::memory_order_relaxed);
        try {
            m_queues[PriorityIndex(task.priority)].push_back(std::move(task));
        } catch (...) {
            m_globalProfiler->submitted.fetch_sub(1, std::memory_order_relaxed);
            m_globalProfiler->queued.fetch_sub(1, std::memory_order_relaxed);
            taskProfiler->submitted.fetch_sub(1, std::memory_order_relaxed);
            taskProfiler->queued.fetch_sub(1, std::memory_order_relaxed);
            throw;
        }
    }

    m_queueCv.notify_one();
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

    auto state = std::make_shared<JobHandle::State>(count);
    auto profiler = ProfilerForDomain(domain);
    if (groupState) {
        groupState->remaining.fetch_add(count, std::memory_order_acq_rel);
    }
    size_t pushed = 0;
    try {
        std::lock_guard<std::mutex> guard(m_queueMutex);
        if (!m_accepting) {
            throw std::runtime_error("JobSystem is shutting down");
        }
        auto &queue = m_queues[PriorityIndex(priority)];
        m_globalProfiler->submitted.fetch_add(count, std::memory_order_relaxed);
        m_globalProfiler->queued.fetch_add(count, std::memory_order_relaxed);
        profiler->submitted.fetch_add(count, std::memory_order_relaxed);
        profiler->queued.fetch_add(count, std::memory_order_relaxed);
        for (auto &job : jobs) {
            try {
                queue.push_back(Task{std::move(job), state, groupState, profiler, domain, priority, m_nextSequence++});
                ++pushed;
            } catch (...) {
                m_globalProfiler->submitted.fetch_sub(count, std::memory_order_relaxed);
                m_globalProfiler->queued.fetch_sub(count, std::memory_order_relaxed);
                profiler->submitted.fetch_sub(count, std::memory_order_relaxed);
                profiler->queued.fetch_sub(count, std::memory_order_relaxed);
                throw;
            }
        }
    } catch (...) {
        if (pushed != 0) {
            std::lock_guard<std::mutex> guard(m_queueMutex);
            auto &queue = m_queues[PriorityIndex(priority)];
            while (pushed-- != 0 && !queue.empty()) {
                queue.pop_back();
            }
        }
        if (groupState) {
            for (uint32_t i = 0; i < count; ++i) {
                CompleteState(groupState);
            }
        }
        throw;
    }

    m_queueCv.notify_all();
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

    // Bound task fan-out to the active worker pool (+1 for the caller helping in Wait)
    // instead of allocating and queueing O(count) heap closures.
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

    auto handle = ScheduleBatch(
        taskCount, [&workerFn](uint32_t) -> JobFn { return workerFn; }, domain, priority);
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

    // Avoid the usual ``count + chunkSize - 1`` form: public callers may use
    // the full uint32 range and that expression wraps before division.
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

    auto handle = ScheduleBatch(
        taskCount, [&workerFn](uint32_t) -> JobFn { return workerFn; }, domain, priority);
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

bool JobSystem::CanRunDomainLocked(JobDomain domain) const
{
    const auto limitIt = m_domainLimits.find(DomainKey(domain));
    if (limitIt == m_domainLimits.end() || limitIt->second == 0) {
        return true;
    }
    const auto activeIt = m_domainActive.find(DomainKey(domain));
    return activeIt == m_domainActive.end() || activeIt->second < limitIt->second;
}

void JobSystem::AcquirePermitLocked(JobDomain domain)
{
    ++m_domainActive[DomainKey(domain)];
}

void JobSystem::ReleasePermit(JobDomain domain, uint32_t count) noexcept
{
    bool limited;
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        const auto key = DomainKey(domain);
        const auto it = m_domainActive.find(key);
        if (it != m_domainActive.end()) {
            if (it->second > count) {
                it->second -= count;
            } else {
                m_domainActive.erase(it);
            }
        }
        limited = m_domainLimits.find(key) != m_domainLimits.end();
    }
    // Returning an unlimited permit cannot make work runnable.
    if (limited) {
        // One returned permit admits one queued task. Waking the entire pool
        // for each short physics job creates contention on the shared queue.
        if (count == 1)
            m_queueCv.notify_one();
        else
            m_queueCv.notify_all();
        m_permitCv.notify_all();
    }
}

bool JobSystem::DequeueTask(Task &task, const std::function<bool(const Task &)> &allowed)
{
    std::lock_guard<std::mutex> guard(m_queueMutex);

    bool hasQueued = false;
    bool hasDomainBlocked = false;
    std::shared_ptr<ProfilerState> blockedProfiler;
    int bestScore = std::numeric_limits<int>::min();
    uint64_t bestSequence = std::numeric_limits<uint64_t>::max();
    size_t bestQueue = 0;
    size_t bestIndex = 0;
    bool found = false;
    const bool fastPath = !allowed && m_domainLimits.empty();
    const bool worker = s_workerSystem == this;

    for (size_t queueIndex = 0; queueIndex < m_queues.size(); ++queueIndex) {
        const auto &queue = m_queues[queueIndex];
        hasQueued = hasQueued || !queue.empty();
        const size_t candidateCount = fastPath && worker ? std::min<size_t>(queue.size(), 1u) : queue.size();
        for (size_t index = 0; index < candidateCount; ++index) {
            const Task &candidate = queue[index];
            if (candidate.affinity == JobAffinity::WorkerOnly && !worker) {
                continue;
            }
            if (allowed && !allowed(candidate)) {
                continue;
            }
            if (!CanRunDomainLocked(candidate.domain)) {
                hasDomainBlocked = true;
                if (!blockedProfiler) {
                    blockedProfiler = candidate.profiler;
                }
                continue;
            }

            const uint64_t age = m_nextSequence > candidate.sequence ? m_nextSequence - candidate.sequence : 0;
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
            // Queues are sequence ordered. The first eligible task is at
            // least as old as every successor at the same base priority.
            break;
        }
    }

    if (!found) {
        if (hasDomainBlocked) {
            m_globalProfiler->blocked.fetch_add(1, std::memory_order_relaxed);
            if (blockedProfiler) {
                blockedProfiler->blocked.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return false;
    }

    auto &queue = m_queues[bestQueue];
    task = std::move(queue[bestIndex]);
    if (bestIndex == 0) {
        queue.pop_front();
    } else {
        queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(bestIndex));
    }
    AcquirePermitLocked(task.domain);
    task.profiler->queued.fetch_sub(1, std::memory_order_relaxed);
    m_globalProfiler->queued.fetch_sub(1, std::memory_order_relaxed);
    return true;
}

bool JobSystem::TryRunOne()
{
    Task task;
    if (!DequeueTask(task, {})) {
        return false;
    }
    Execute(std::move(task), false);
    return true;
}

bool JobSystem::TryRunOneForWait(const JobHandle &handle, WaitPolicy policy)
{
    Task task;
    auto allowed = [this, &handle, policy](const Task &candidate) {
        if (candidate.state == handle.m_state || candidate.groupState == handle.m_state) {
            return true;
        }
        if (policy == WaitPolicy::HelpDependency)
            return false;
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
    if (!DequeueTask(task, allowed)) {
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
    std::unique_lock<std::mutex> lock(m_queueMutex);
    // A single task submission must wake a worker, even when a limited
    // domain has an execution context waiting to reacquire its permit.
    m_permitCv.wait(lock, [this, context] {
        return CanRunDomainLocked(context->domain) || m_state.load(std::memory_order_acquire) == State::Stopped;
    });
    if (m_state.load(std::memory_order_acquire) != State::Stopped) {
        AcquirePermitLocked(context->domain);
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
        if (policy == WaitPolicy::Passive || !TryRunOneForWait(handle, policy)) {
            std::unique_lock<std::mutex> lock(handle.m_state->completionMutex);
            handle.m_state->completionCv.wait_for(lock, std::chrono::milliseconds(1),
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
                        std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(1)));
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
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        if (maxConcurrency == 0) {
            m_domainLimits.erase(DomainKey(domain));
        } else {
            m_domainLimits[DomainKey(domain)] = maxConcurrency;
        }
    }
    m_queueCv.notify_all();
    m_permitCv.notify_all();
}

uint32_t JobSystem::GetDomainConcurrency(JobDomain domain) const
{
    std::lock_guard<std::mutex> lock(m_queueMutex);
    const auto it = m_domainLimits.find(DomainKey(domain));
    return it == m_domainLimits.end() ? 0u : it->second;
}

uint32_t JobSystem::GetDomainActiveCount(JobDomain domain) const
{
    std::lock_guard<std::mutex> lock(m_queueMutex);
    const auto it = m_domainActive.find(DomainKey(domain));
    return it == m_domainActive.end() ? 0u : it->second;
}

JobProfilerCounters JobSystem::Snapshot(const std::shared_ptr<ProfilerState> &state)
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
    return Snapshot(m_globalProfiler);
}

JobProfilerCounters JobSystem::GetProfilerCounters(JobDomain domain) const
{
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    const auto it = m_domainProfilers.find(DomainKey(domain));
    return it == m_domainProfilers.end() ? JobProfilerCounters{} : Snapshot(it->second);
}

void JobSystem::ResetProfilerCounters()
{
    auto reset = [](const std::shared_ptr<ProfilerState> &state) {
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
        // Live gauges belong to enqueue/dequeue and execution, not to the
        // profiling interval. Jobs already in flight will still decrement them.
    };
    reset(m_globalProfiler);
    std::lock_guard<std::mutex> lock(m_profilerMutex);
    for (const auto &entry : m_domainProfilers) {
        reset(entry.second);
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
    {
        std::unique_lock<std::mutex> lock(m_queueMutex);
        m_permitCv.wait(lock, [this, domain] { return CanRunDomainLocked(domain); });
        AcquirePermitLocked(domain);
    }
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

void JobSystem::RunInDomainWithWorkers(JobDomain domain, uint32_t workers, const std::function<void(bool)> &job)
{
    RunInDomain(domain, [&] {
        bool reserved;
        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            const auto key = DomainKey(domain);
            const auto limit = m_domainLimits.find(key);
            auto &active = m_domainActive.at(key);
            reserved = limit == m_domainLimits.end() || (active < limit->second && workers <= limit->second - active);
            if (reserved)
                active += workers;
        }
        try {
            job(reserved);
        } catch (...) {
            if (reserved)
                ReleasePermit(domain, workers);
            throw;
        }
        if (reserved)
            ReleasePermit(domain, workers);
    });
}

size_t JobSystem::GetQueuedTaskCount() const
{
    std::lock_guard<std::mutex> guard(m_queueMutex);
    size_t count = 0;
    for (const auto &queue : m_queues) {
        count += queue.size();
    }
    return count;
}

void JobSystem::WorkerLoop()
{
    s_workerSystem = this;
    for (;;) {
        Task task;
        {
            std::unique_lock<std::mutex> guard(m_queueMutex);
            m_queueCv.wait(guard, [this] {
                for (const auto &queue : m_queues) {
                    if (!queue.empty()) {
                        return true;
                    }
                }
                return m_stopRequested;
            });
            bool hasQueued = false;
            for (const auto &queue : m_queues) {
                hasQueued = hasQueued || !queue.empty();
            }
            if (m_stopRequested && !hasQueued) {
                s_workerSystem = nullptr;
                return;
            }
        }
        if (!DequeueTask(task, {})) {
            std::unique_lock<std::mutex> idleLock(m_queueMutex);
            m_queueCv.wait_for(idleLock, std::chrono::milliseconds(1));
            continue;
        }
        Execute(std::move(task), false);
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
    m_globalProfiler->started.fetch_add(1, std::memory_order_relaxed);
    m_globalProfiler->running.fetch_add(1, std::memory_order_relaxed);
    task.profiler->started.fetch_add(1, std::memory_order_relaxed);
    task.profiler->running.fetch_add(1, std::memory_order_relaxed);
    if (helped) {
        m_globalProfiler->helped.fetch_add(1, std::memory_order_relaxed);
        task.profiler->helped.fetch_add(1, std::memory_order_relaxed);
    }

    ExecutionContext context{this, task.domain, task.state, task.groupState, true};
    ExecutionContext *previous = s_currentContext;
    s_currentContext = &context;

    const bool cancelled = task.state->cancelRequested.load(std::memory_order_acquire) ||
                           (task.groupState && task.groupState->cancelRequested.load(std::memory_order_acquire));
    if (cancelled) {
        task.state->cancelRequested.store(true, std::memory_order_release);
        m_globalProfiler->cancelled.fetch_add(1, std::memory_order_relaxed);
        task.profiler->cancelled.fetch_add(1, std::memory_order_relaxed);
    } else {
        try {
            task.fn();
        } catch (...) {
            const auto failure = std::current_exception();
            RecordFailure(task.state, failure);
            RecordFailure(task.groupState, failure);
            m_globalProfiler->failed.fetch_add(1, std::memory_order_relaxed);
            task.profiler->failed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Completion also retires the callback's captures. A group fence must
    // not release an engine owner while its last task still owns resources.
    task.fn = {};
    if (context.ownsPermit) {
        context.ownsPermit = false;
        ReleasePermit(task.domain);
    }
    m_activeTasks.fetch_sub(1, std::memory_order_acq_rel);
    m_globalProfiler->running.fetch_sub(1, std::memory_order_relaxed);
    task.profiler->running.fetch_sub(1, std::memory_order_relaxed);
    m_globalProfiler->completed.fetch_add(1, std::memory_order_relaxed);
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
    {
        std::lock_guard<std::mutex> guard(m_queueMutex);
        m_accepting = false;
        m_stopRequested = true;
    }
    m_queueCv.notify_all();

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
        std::unique_lock lock(m_queueMutex);
        m_queueCv.wait(lock, [this] { return m_externalWork == 0; });
        m_state.store(State::Stopped, std::memory_order_release);
    }
    m_queueCv.notify_all();
    m_permitCv.notify_all();
}

} // namespace infernux
