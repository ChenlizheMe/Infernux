/**
 * @file InfernuxJoltJobSystemAdapter.cpp
 * @brief Jolt JobSystem implementation backed by Infernux JobSystem.
 */

#include <Jolt/Jolt.h>
#include <Jolt/Core/Color.h>

#include "InfernuxJoltJobSystemAdapter.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <stdexcept>
#include <thread>

namespace infernux
{

class InfernuxJoltJobSystemAdapter::AdapterJob final : public JPH::JobSystem::Job
{
  public:
    AdapterJob(const char *name, JPH::ColorArg color, InfernuxJoltJobSystemAdapter *owner,
               const JPH::JobSystem::JobFunction &function, uint32_t dependencies)
        : JPH::JobSystem::Job(
              name, color, owner, [this] { Invoke(); }, dependencies),
          m_owner(owner), m_function(function)
    {
    }

    bool AttachBarrier(JPH::JobSystem::Barrier *barrier)
    {
        return SetBarrier(barrier);
    }

    void AddExternalReference()
    {
        AddRef();
    }

    void ReleaseExternalReference()
    {
        Release();
    }

    void Run()
    {
        Execute();
    }

    void AddWrapperRef() noexcept
    {
        m_wrapperRefs.fetch_add(1, std::memory_order_relaxed);
    }

    bool ReleaseWrapperRefAndCheckAbandoned() noexcept
    {
        if (m_wrapperRefs.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
            !m_wrapperExecuted.load(std::memory_order_acquire)) {
            m_wrapperAbandoned.store(true, std::memory_order_release);
            m_owner->m_abandonedWrappers.fetch_add(1, std::memory_order_acq_rel);
            return true;
        }
        return false;
    }

    void MarkWrapperExecuted() noexcept
    {
        m_wrapperExecuted.store(true, std::memory_order_release);
    }

    bool TakeWrapperAbandoned() noexcept
    {
        if (m_wrapperAbandoned.exchange(false, std::memory_order_acq_rel)) {
            m_owner->m_abandonedWrappers.fetch_sub(1, std::memory_order_acq_rel);
            return true;
        }
        return false;
    }

    void PublishStandaloneExecution(infernux::JobHandle handle)
    {
        std::lock_guard<std::mutex> lock(m_executionMutex);
        m_execution = std::move(handle);
        m_hasStandaloneExecution.store(true, std::memory_order_release);
    }

    infernux::JobHandle GetStandaloneExecution()
    {
        if (!m_hasStandaloneExecution.load(std::memory_order_acquire))
            return {};
        std::lock_guard<std::mutex> lock(m_executionMutex);
        return m_execution;
    }

    InfernuxJoltJobSystemAdapter *Owner() const noexcept
    {
        return m_owner;
    }

  private:
    // Jolt marks the job done and signals its barrier only after the callback returns.
    void Invoke() noexcept
    {
        try {
            m_function();
        } catch (...) {
            m_owner->RecordCaughtException(std::current_exception());
        }
    }

    InfernuxJoltJobSystemAdapter *m_owner = nullptr;
    JPH::JobSystem::JobFunction m_function;
    std::atomic<uint32_t> m_wrapperRefs{0};
    std::atomic<bool> m_wrapperExecuted{false};
    std::atomic<bool> m_wrapperAbandoned{false};
    std::atomic<bool> m_hasStandaloneExecution{false};
    mutable std::mutex m_executionMutex;
    infernux::JobHandle m_execution;
};

class InfernuxJoltJobSystemAdapter::BarrierImpl final : public JPH::JobSystem::Barrier
{
  public:
    explicit BarrierImpl(InfernuxJoltJobSystemAdapter *owner) : m_owner(owner)
    {
        m_jobs.reserve(64);
    }

    ~BarrierImpl() override
    {
        ResetJobs();
    }

    void ResetJobs()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (AdapterJob *job : m_jobs) {
            job->ReleaseExternalReference();
        }
        m_jobs.clear();
    }

    void AddJob(const JPH::JobSystem::JobHandle &handle) override
    {
        AddJobs(&handle, 1);
    }

    void AddJobs(const JPH::JobSystem::JobHandle *handles, uint32_t count) override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (uint32_t index = 0; index < count; ++index) {
            auto *job = static_cast<AdapterJob *>(handles[index].GetPtr());
            if (!job)
                continue;
            // Increment pending before SetBarrier: as soon as SetBarrier succeeds,
            // a worker finishing concurrently may invoke OnJobFinished().
            job->AddExternalReference();
            m_pending.fetch_add(1, std::memory_order_acq_rel);
            if (!job->AttachBarrier(this)) {
                m_pending.fetch_sub(1, std::memory_order_acq_rel);
                job->ReleaseExternalReference();
                continue;
            }
            m_jobs.push_back(job);
        }
    }

    void Wait()
    {
        std::vector<AdapterJob *> snapshot;
        for (;;) {
            if (m_pending.load(std::memory_order_acquire) == 0) {
                ReleaseCompleted();
                return;
            }

            TaskGroup *group = m_owner->m_activeFrameGroup.load(std::memory_order_acquire);
            if (group && m_owner->m_jobSystem->RunPendingJobs(*group, 1))
                continue;

            if (m_pending.load(std::memory_order_acquire) == 0) {
                ReleaseCompleted();
                return;
            }

            const uint64_t generation = m_owner->m_progress.load(std::memory_order_acquire);
            bool helped = false;
            if (!group || m_owner->m_abandonedWrappers.load(std::memory_order_acquire) != 0) {
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    ReleaseCompletedLocked();
                    if (m_pending.load(std::memory_order_acquire) == 0)
                        return;
                    snapshot = m_jobs;
                }

                for (AdapterJob *job : snapshot) {
                    if (job->IsDone())
                        continue;
                    if (job->TakeWrapperAbandoned()) {
                        m_owner->m_jobSystem->RunInDomain(JobDomain::Physics, [job] { job->Run(); });
                        helped = true;
                        continue;
                    }
                    if (!group) {
                        const infernux::JobHandle execution = job->GetStandaloneExecution();
                        if (execution.IsValid()) {
                            try {
                                m_owner->m_jobSystem->Wait(execution);
                            } catch (const JobCancelled &) {
                                if (!job->IsDone()) {
                                    m_owner->m_jobSystem->RunInDomain(JobDomain::Physics, [job] { job->Run(); });
                                }
                            }
                            helped = true;
                        }
                    }
                }
            }

            if (!helped && m_pending.load(std::memory_order_acquire) != 0) {
                for (int spin = 0; spin < 24 && m_pending.load(std::memory_order_acquire) != 0; ++spin) {
                    if (group && m_owner->m_jobSystem->RunPendingJobs(*group, 1)) {
                        helped = true;
                        break;
                    }
                    std::this_thread::yield();
                }
            }
            if (!helped && m_pending.load(std::memory_order_acquire) != 0) {
                m_waiters.fetch_add(1, std::memory_order_acq_rel);
                m_owner->m_barrierWaiters.fetch_add(1, std::memory_order_seq_cst);
                if (m_pending.load(std::memory_order_acquire) != 0 &&
                    m_owner->m_progress.load(std::memory_order_seq_cst) == generation &&
                    (!group || !m_owner->m_jobSystem->RunPendingJobs(*group, 1))) {
                    std::unique_lock<std::mutex> waitLock(m_waitMutex);
                    m_waitCv.wait_for(waitLock, std::chrono::microseconds(50), [this, generation] {
                        return m_pending.load(std::memory_order_acquire) == 0 ||
                               m_owner->m_progress.load(std::memory_order_acquire) != generation;
                    });
                }
                m_owner->m_barrierWaiters.fetch_sub(1, std::memory_order_acq_rel);
                m_waiters.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }

    void WakeWaiters()
    {
        if (m_waiters.load(std::memory_order_acquire) != 0) {
            std::lock_guard<std::mutex> lock(m_waitMutex);
            m_waitCv.notify_all();
        }
    }

  protected:
    void OnJobFinished(JPH::JobSystem::Job *) override
    {
        if (m_pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            WakeWaiters();
        }
    }

  private:
    void ReleaseCompleted()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        ReleaseCompletedLocked();
    }

    void ReleaseCompletedLocked()
    {
        const auto end = std::remove_if(m_jobs.begin(), m_jobs.end(), [](AdapterJob *job) {
            if (job->IsDone()) {
                job->ReleaseExternalReference();
                return true;
            }
            return false;
        });
        m_jobs.erase(end, m_jobs.end());
    }

    InfernuxJoltJobSystemAdapter *m_owner = nullptr;
    std::mutex m_mutex;
    std::vector<AdapterJob *> m_jobs;
    std::atomic<uint32_t> m_pending{0};
    std::atomic<uint32_t> m_waiters{0};
    std::mutex m_waitMutex;
    std::condition_variable m_waitCv;
};

InfernuxJoltJobSystemAdapter::InfernuxJoltJobSystemAdapter(uint32_t maxJobs, uint32_t maxBarriers,
                                                           uint32_t maxConcurrency)
    : m_jobSystem(&infernux::JobSystem::Get()), m_maxJobs(maxJobs), m_maxBarriers(maxBarriers),
      m_maxConcurrency(maxConcurrency), m_jobPool(std::make_unique<JPH::FixedSizeFreeList<AdapterJob>>())
{
    if (!infernux::JobSystem::IsAvailable()) {
        throw std::logic_error("InfernuxJoltJobSystemAdapter requires an initialized Infernux JobSystem");
    }
    if (maxJobs == 0 || maxBarriers == 0) {
        throw std::invalid_argument("InfernuxJoltJobSystemAdapter limits must be non-zero");
    }
    uint32_t pageSize = 1;
    while (pageSize < maxJobs && pageSize < 1024u)
        pageSize <<= 1;
    const uint32_t poolCapacity = ((maxJobs + pageSize - 1u) / pageSize) * pageSize;
    m_jobPool->Init(poolCapacity, pageSize);
    m_barriers.reserve(maxBarriers);
    m_freeBarriers.reserve(maxBarriers);
    for (uint32_t i = 0; i < maxBarriers; ++i) {
        auto barrier = std::make_unique<BarrierImpl>(this);
        m_freeBarriers.push_back(barrier.get());
        m_barriers.push_back(std::move(barrier));
    }
}

InfernuxJoltJobSystemAdapter::~InfernuxJoltJobSystemAdapter()
{
    Shutdown();
}

int InfernuxJoltJobSystemAdapter::GetMaxConcurrency() const
{
    const uint32_t domainLimit = m_jobSystem->GetDomainConcurrency(JobDomain::Physics);
    if (domainLimit != 0) {
        return static_cast<int>(domainLimit);
    }
    if (m_maxConcurrency != 0) {
        return static_cast<int>(m_maxConcurrency);
    }
    return static_cast<int>(std::max<uint32_t>(1u, m_jobSystem->GetWorkerCount() + 1u));
}

JPH::JobSystem::JobHandle InfernuxJoltJobSystemAdapter::CreateJob(const char *name, JPH::ColorArg color,
                                                                  const JPH::JobSystem::JobFunction &jobFunction,
                                                                  uint32_t numDependencies)
{
    uint32_t live = m_liveJobs.load(std::memory_order_acquire);
    for (;;) {
        if (!m_accepting.load(std::memory_order_acquire)) {
            throw std::runtime_error("Jolt job submission rejected after adapter shutdown");
        }
        if (live >= m_maxJobs) {
            std::unique_lock<std::mutex> capacityLock(m_stateMutex);
            m_capacityWaiters.fetch_add(1, std::memory_order_acq_rel);
            m_jobCapacityCv.wait(capacityLock, [this] {
                return m_liveJobs.load(std::memory_order_acquire) < m_maxJobs ||
                       !m_accepting.load(std::memory_order_acquire);
            });
            m_capacityWaiters.fetch_sub(1, std::memory_order_acq_rel);
            live = m_liveJobs.load(std::memory_order_acquire);
            continue;
        }
        if (m_liveJobs.compare_exchange_weak(live, live + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            break;
    }
    if (!jobFunction) {
        const uint32_t prev = m_liveJobs.fetch_sub(1, std::memory_order_acq_rel);
        if (prev >= m_maxJobs && m_capacityWaiters.load(std::memory_order_acquire) != 0) {
            std::lock_guard<std::mutex> lock(m_stateMutex);
            m_jobCapacityCv.notify_one();
        }
        throw std::invalid_argument("Jolt job requires a callable");
    }

    uint32_t index = JPH::FixedSizeFreeList<AdapterJob>::cInvalidObjectIndex;
    try {
        index = m_jobPool->ConstructObject(name, color, this, jobFunction, numDependencies);
    } catch (...) {
        const uint32_t prev = m_liveJobs.fetch_sub(1, std::memory_order_acq_rel);
        if (prev >= m_maxJobs && m_capacityWaiters.load(std::memory_order_acquire) != 0) {
            std::lock_guard<std::mutex> lock(m_stateMutex);
            m_jobCapacityCv.notify_one();
        }
        throw;
    }
    if (index == JPH::FixedSizeFreeList<AdapterJob>::cInvalidObjectIndex) {
        const uint32_t prev = m_liveJobs.fetch_sub(1, std::memory_order_acq_rel);
        if (prev >= m_maxJobs && m_capacityWaiters.load(std::memory_order_acquire) != 0) {
            std::lock_guard<std::mutex> lock(m_stateMutex);
            m_jobCapacityCv.notify_one();
        }
        throw std::runtime_error("Jolt job pool exhausted");
    }
    AdapterJob *job = &m_jobPool->Get(index);
    JPH::JobSystem::JobHandle handle(job);
    if (numDependencies == 0) {
        QueueJob(job);
    }
    return handle;
}

JPH::JobSystem::Barrier *InfernuxJoltJobSystemAdapter::CreateBarrier()
{
    if (!m_accepting.load(std::memory_order_acquire))
        return nullptr;
    std::lock_guard<std::mutex> lock(m_stateMutex);
    if (!m_accepting.load(std::memory_order_acquire) || m_freeBarriers.empty()) {
        return nullptr;
    }
    BarrierImpl *result = m_freeBarriers.back();
    m_freeBarriers.pop_back();
    return result;
}

void InfernuxJoltJobSystemAdapter::DestroyBarrier(JPH::JobSystem::Barrier *barrier)
{
    if (barrier == nullptr) {
        return;
    }
    auto *target = static_cast<BarrierImpl *>(barrier);
    target->Wait();
    target->ResetJobs();
    std::lock_guard<std::mutex> lock(m_stateMutex);
    m_freeBarriers.push_back(target);
}

void InfernuxJoltJobSystemAdapter::WaitForJobs(JPH::JobSystem::Barrier *barrier)
{
    if (barrier == nullptr) {
        return;
    }
    static_cast<BarrierImpl *>(barrier)->Wait();
}

void InfernuxJoltJobSystemAdapter::BeginFrame(TaskGroup &group)
{
    if (group.GetDomain() != JobDomain::Physics || group.IsClosed() || group.IsCancellationRequested()) {
        throw std::invalid_argument("Jolt adapter requires a Physics job group");
    }
    std::lock_guard<std::mutex> lock(m_stateMutex);
    if (!m_accepting.load(std::memory_order_acquire) || m_activeFrameGroup.load(std::memory_order_relaxed) != nullptr) {
        throw std::logic_error("Jolt adapter frame group is unavailable");
    }
    m_sequentialFrame.store(GetMaxConcurrency() == 1, std::memory_order_release);
    m_activeFrameGroup.store(&group, std::memory_order_release);
}

void InfernuxJoltJobSystemAdapter::EndFrame()
{
    std::lock_guard<std::mutex> lock(m_stateMutex);
    m_activeFrameGroup.store(nullptr, std::memory_order_release);
    m_sequentialFrame.store(false, std::memory_order_release);
}

void InfernuxJoltJobSystemAdapter::Shutdown() noexcept
{
    m_accepting.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        m_activeFrameGroup.store(nullptr, std::memory_order_release);
        m_sequentialFrame.store(false, std::memory_order_release);
    }
    m_jobCapacityCv.notify_all();
    NotifyProgress();
}

void InfernuxJoltJobSystemAdapter::QueueJob(JPH::JobSystem::Job *rawJob)
{
    QueueOne(static_cast<AdapterJob *>(rawJob), true);
}

void InfernuxJoltJobSystemAdapter::QueueJobs(JPH::JobSystem::Job **rawJobs, uint32_t count)
{
    if (count == 0) {
        return;
    }
    TaskGroup *group = m_activeFrameGroup.load(std::memory_order_acquire);
    const bool sequential = m_sequentialFrame.load(std::memory_order_acquire);
    if (!sequential && group != nullptr && count > 1) {
        struct WrapperTask
        {
            JPH::JobSystem::JobHandle ref;

            explicit WrapperTask(const JPH::JobSystem::JobHandle &handle) noexcept : ref(handle)
            {
                if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr()))
                    ptr->AddWrapperRef();
            }
            WrapperTask(const WrapperTask &other) noexcept : ref(other.ref)
            {
                if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr()))
                    ptr->AddWrapperRef();
            }
            WrapperTask(WrapperTask &&other) noexcept : ref(std::move(other.ref))
            {
            }
            WrapperTask &operator=(const WrapperTask &) = delete;
            WrapperTask &operator=(WrapperTask &&) = delete;
            ~WrapperTask()
            {
                if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr())) {
                    if (ptr->ReleaseWrapperRefAndCheckAbandoned())
                        ptr->Owner()->NotifyProgress();
                }
            }
            void operator()() const
            {
                auto *ptr = static_cast<AdapterJob *>(ref.GetPtr());
                ptr->MarkWrapperExecuted();
                ptr->Run();
            }
        };

        std::vector<JPH::JobSystem::JobHandle> validRefs;
        validRefs.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (rawJobs[i] != nullptr)
                validRefs.emplace_back(static_cast<AdapterJob *>(rawJobs[i]));
        }
        const uint32_t validCount = static_cast<uint32_t>(validRefs.size());
        if (validCount > 0) {
            try {
                m_jobSystem->ScheduleBatchDetached(*group, validCount,
                                                   [&validRefs](uint32_t index) -> infernux::JobSystem::JobFn {
                                                       return infernux::JobSystem::JobFn(WrapperTask(validRefs[index]));
                                                   });
                if (m_barrierWaiters.load(std::memory_order_acquire) != 0)
                    NotifyProgress();
                return;
            } catch (...) {
                for (const auto &reference : validRefs) {
                    m_jobSystem->RunInDomain(JobDomain::Physics,
                                             [reference] { static_cast<AdapterJob *>(reference.GetPtr())->Run(); });
                }
                return;
            }
        }
        return;
    }

    for (uint32_t index = 0; index < count; ++index) {
        QueueOne(static_cast<AdapterJob *>(rawJobs[index]), false);
    }
    if (m_barrierWaiters.load(std::memory_order_acquire) != 0) {
        NotifyProgress();
    }
}

void InfernuxJoltJobSystemAdapter::QueueOne(AdapterJob *job, bool notifyWaiters)
{
    if (job == nullptr) {
        return;
    }

    TaskGroup *group = m_activeFrameGroup.load(std::memory_order_acquire);
    const bool sequential = m_sequentialFrame.load(std::memory_order_acquire);

    const JPH::JobSystem::JobHandle reference(job);
    if (sequential) {
        m_jobSystem->RunInDomain(JobDomain::Physics,
                                 [reference] { static_cast<AdapterJob *>(reference.GetPtr())->Run(); });
        return;
    }

    struct WrapperTask
    {
        JPH::JobSystem::JobHandle ref;

        explicit WrapperTask(const JPH::JobSystem::JobHandle &handle) noexcept : ref(handle)
        {
            if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr()))
                ptr->AddWrapperRef();
        }
        WrapperTask(const WrapperTask &other) noexcept : ref(other.ref)
        {
            if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr()))
                ptr->AddWrapperRef();
        }
        WrapperTask(WrapperTask &&other) noexcept : ref(std::move(other.ref))
        {
        }
        WrapperTask &operator=(const WrapperTask &) = delete;
        WrapperTask &operator=(WrapperTask &&) = delete;
        ~WrapperTask()
        {
            if (auto *ptr = static_cast<AdapterJob *>(ref.GetPtr())) {
                if (ptr->ReleaseWrapperRefAndCheckAbandoned())
                    ptr->Owner()->NotifyProgress();
            }
        }
        void operator()() const
        {
            auto *ptr = static_cast<AdapterJob *>(ref.GetPtr());
            ptr->MarkWrapperExecuted();
            ptr->Run();
        }
    };

    try {
        if (group != nullptr) {
            m_jobSystem->ScheduleDetached(*group, WrapperTask(reference));
            if (notifyWaiters && m_barrierWaiters.load(std::memory_order_acquire) != 0)
                NotifyProgress();
        } else {
            auto execution = m_jobSystem->Schedule(WrapperTask(reference), JobDomain::Physics, JobPriority::Critical);
            job->PublishStandaloneExecution(std::move(execution));
            NotifyProgress();
        }
    } catch (...) {
        m_jobSystem->RunInDomain(JobDomain::Physics,
                                 [reference] { static_cast<AdapterJob *>(reference.GetPtr())->Run(); });
    }
}

void InfernuxJoltJobSystemAdapter::FreeJob(JPH::JobSystem::Job *rawJob)
{
    m_jobPool->DestructObject(static_cast<AdapterJob *>(rawJob));
    const uint32_t prev = m_liveJobs.fetch_sub(1, std::memory_order_acq_rel);
    if (prev >= m_maxJobs && m_capacityWaiters.load(std::memory_order_acquire) != 0) {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        m_jobCapacityCv.notify_one();
    }
}

std::exception_ptr InfernuxJoltJobSystemAdapter::TakeFirstException() noexcept
{
    std::lock_guard<std::mutex> lock(m_stateMutex);
    std::exception_ptr out = m_firstException;
    m_firstException = nullptr;
    return out;
}

void InfernuxJoltJobSystemAdapter::RethrowIfFailed()
{
    if (auto exc = TakeFirstException())
        std::rethrow_exception(exc);
}

void InfernuxJoltJobSystemAdapter::RecordCaughtException(std::exception_ptr exception) noexcept
{
    m_caughtExceptions.fetch_add(1, std::memory_order_relaxed);
    if (exception) {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        if (!m_firstException)
            m_firstException = std::move(exception);
    }
}

void InfernuxJoltJobSystemAdapter::NotifyProgress()
{
    m_progress.fetch_add(1, std::memory_order_seq_cst);
    if (m_barrierWaiters.load(std::memory_order_seq_cst) == 0)
        return;
    std::lock_guard<std::mutex> lock(m_stateMutex);
    for (const auto &barrier : m_barriers)
        barrier->WakeWaiters();
}

} // namespace infernux
