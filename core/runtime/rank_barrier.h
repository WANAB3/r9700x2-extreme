/* rank_barrier.h -- the release point for the tensor-parallel rank threads.
 *
 * Radiance is one process with one thread per rank, each owning one device (spec §1), so the step
 * batch is shared by pointer rather than serialised to other processes. The barrier only
 * establishes happens-before between the scheduler's release and each rank's first rad_issue, and
 * between the ranks' last issue and the scheduler's next batch build. A condvar round trip costs
 * ~1-2 us; an IPC broadcast of the batch costs tens of microseconds per step.
 *
 * Generation-based (sense reversal), so a fast rank re-entering for the next step cannot slip
 * through a barrier its slower peers have not left yet.
 */
#pragma once
#include "../rad_core.h"

#include <atomic>
#include <condition_variable>
#include <mutex>

namespace rad {

class RankBarrier {
public:
    explicit RankBarrier(int n_ranks) : n_(n_ranks < 1 ? 1 : n_ranks) {}

    RankBarrier(const RankBarrier&) = delete;
    RankBarrier& operator=(const RankBarrier&) = delete;

    void arrive_and_wait(int spin_us = 0);

    /* Wake any sleeping peers for `spin_us` microseconds before the next barrier arrival so they
     * catch it via spin without a futex wakeup on the critical path. Safe to call at any time. */
    void prewarm(int spin_us);

    /* Release everyone regardless of how many have arrived, and make every later arrival return
     * at once. Called on shutdown and on a device fault, so ranks are not left parked on a barrier
     * an exited rank can no longer complete; the engine must be able to exit (spec §17). */
    void abort();

private:
    std::mutex              m_;
    std::condition_variable cv_;
    int                     n_;
    std::atomic<int>        waiting_{0};
    std::atomic<uint64_t>   gen_{0};
    std::atomic<int>        sleepers_{0};
    std::atomic<uint64_t>   prewarm_gen_{~uint64_t(0)};
    std::atomic<int>        prewarm_us_{0};
    std::atomic<bool>       aborted_{false};
};

}  /* namespace rad */
