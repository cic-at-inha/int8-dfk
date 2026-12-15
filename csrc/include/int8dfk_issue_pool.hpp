#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime_api.h>

namespace int8dfk {

// A tiny persistent host-issue pool.  It is intentionally not a GPU work
// scheduler: every task still submits to the caller's single CUDA stream, so
// device ordering and numerical operations are unchanged.  Its only purpose is
// to overlap the CPU-side launch preparation performed inside libgint for
// independent auxiliary-type ranges.
class HostIssuePool {
public:
    HostIssuePool(int thread_count, int device_ordinal)
        : thread_count_(std::max(1, thread_count)),
          device_ordinal_(device_ordinal) {
        workers_.reserve(static_cast<size_t>(thread_count_ - 1));
        for (int worker = 1; worker < thread_count_; ++worker) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    HostIssuePool(const HostIssuePool&) = delete;
    HostIssuePool& operator=(const HostIssuePool&) = delete;

    ~HostIssuePool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    int thread_count() const noexcept { return thread_count_; }
    cudaError_t initialization_status() const noexcept { return init_status_; }

    void run(int count, std::function<void(int)> task) {
        if (count <= 0) return;
        if (workers_.empty()) {
            for (int index = 0; index < count; ++index) task(index);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_ = std::move(task);
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            workers_left_ = static_cast<int>(workers_.size());
            ++generation_;
        }
        work_ready_.notify_all();

        // The calling thread participates.  A two-thread setting therefore
        // means one persistent worker plus this thread, not two extra workers.
        drain_current_task();
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_done_.wait(lock, [this]() { return workers_left_ == 0; });
            task_ = {};
        }
    }

private:
    void drain_current_task() {
        for (;;) {
            const int index = next_.fetch_add(1, std::memory_order_relaxed);
            if (index >= count_) return;
            task_(index);
        }
    }

    void worker_loop() {
        // CUDA's current device is per host thread.  Pin every worker to the
        // context's device once; the explicit stream handle is supplied by the
        // task and remains the ordering authority.
        const cudaError_t status = cudaSetDevice(device_ordinal_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (init_status_ == cudaSuccess && status != cudaSuccess) {
                init_status_ = status;
            }
        }
        uint64_t seen_generation = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_ready_.wait(lock, [this, seen_generation]() {
                    return stopping_ || generation_ != seen_generation;
                });
                if (stopping_) return;
                seen_generation = generation_;
            }
            // A failed worker must never issue on whatever device happens to
            // be current.  The calling thread drains the remaining indices;
            // run() then exposes init_status_ after its completion barrier.
            if (status == cudaSuccess) drain_current_task();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --workers_left_;
                if (workers_left_ == 0) work_done_.notify_one();
            }
        }
    }

    int thread_count_ = 1;
    int device_ordinal_ = 0;
    std::vector<std::thread> workers_;
    std::atomic<int> next_{0};
    int count_ = 0;
    std::function<void(int)> task_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_done_;
    uint64_t generation_ = 0;
    int workers_left_ = 0;
    cudaError_t init_status_ = cudaSuccess;
    bool stopping_ = false;
};

}  // namespace int8dfk
