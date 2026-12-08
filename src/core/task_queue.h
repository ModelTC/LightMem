#pragma once

#include "core/cache_task.h"
#include "core/error.h"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <utility>

namespace cache::queue {

/**
 * @brief Task queue class that stores all tasks & controls task state.
 *
 */
class TaskQueue {
public:
  TaskQueue() = default;
  TaskQueue(const TaskQueue &) = delete;
  TaskQueue &operator=(const TaskQueue &) = delete;

  cache::error::LMError_t submit(const std::shared_ptr<cache::task::CacheTask> &task) {
    if (task->blocks.empty()) {
      return cache::error::LM_SUCCESS;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push({task, 0});
    }
    if (task->blocks.size() == 1) {
      ready_.notify_one();
    } else {
      ready_.notify_all();
    }
    return cache::error::LM_SUCCESS;
  }

  std::pair<std::shared_ptr<cache::task::CacheTask>, cache::task::CacheBlock *> wait_and_claim() {
    for (;;) {
      std::shared_ptr<cache::task::CacheTask> task;
      cache::task::CacheBlock *block;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stopped_ || !tasks_.empty(); });
        if (stopped_) {
          return {};
        }
        auto &pending = tasks_.front();
        task = pending.task;
        block = task->blocks[pending.next_block++].get();
        if (pending.next_block == task->blocks.size()) {
          tasks_.pop();
        }
      }

      std::lock_guard<std::mutex> lock(task->state_mutex);
      if (block->state == cache::task::State::Aborted) {
        continue;
      }
      block->state = cache::task::State::Working;
      return {std::move(task), block};
    }
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
    }
    ready_.notify_all();
  }

private:
  struct PendingTask {
    std::shared_ptr<cache::task::CacheTask> task;
    std::size_t next_block;
  };

  std::mutex mutex_;
  std::condition_variable ready_;
  std::queue<PendingTask> tasks_;
  bool stopped_ = false;
};

} // namespace cache::queue
