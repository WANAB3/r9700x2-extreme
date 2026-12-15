/* rank_barrier.cpp -- hybrid spin-then-condvar barrier for low-jitter MTP rounds. */
#include "rank_barrier.h"

#include <chrono>

namespace rad {

void RankBarrier::arrive_and_wait(int spin_us) {
    if (aborted_.load(std::memory_order_acquire)) return;

    const uint64_t my_gen = gen_.load(std::memory_order_acquire);
    if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
        /* Last one in resets the counter and flips the generation before releasing peers. */
        waiting_.store(0, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(m_);
            cv_.notify_all();
        }
        return;
    }

    if (spin_us > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0;; ++it) {
            if (aborted_.load(std::memory_order_acquire) ||
                gen_.load(std::memory_order_acquire) != my_gen)
                return;
            if ((it & 255u) == 255u) {
                const double elapsed = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed >= (double)spin_us) break;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }

    sleepers_.fetch_add(1, std::memory_order_seq_cst);
    {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] {
            return aborted_.load(std::memory_order_acquire) ||
                   gen_.load(std::memory_order_acquire) != my_gen;
        });
    }
    sleepers_.fetch_sub(1, std::memory_order_release);
}

void RankBarrier::abort() {
    aborted_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(m_);
        waiting_.store(0, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_.notify_all();
}

}  /* namespace rad */
