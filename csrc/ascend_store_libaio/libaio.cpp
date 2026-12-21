// SPDX-License-Identifier: Apache-2.0
// One Linux AIO queue and aligned pageable staging area per transfer thread.
#include <acl/acl_rt.h>
#include <libaio.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <system_error>
#include <vector>

namespace py = pybind11;

namespace {
constexpr size_t kPage = 4096;
constexpr size_t kMaxDepth = 1024;
constexpr size_t kMaxCopies = 1024;
constexpr size_t kMaxIoBytes = 0x7ffff000;
constexpr long kNsPerSecond = 1000000000L;
using Vectors = std::vector<std::vector<size_t>>;
using Range = std::pair<uintptr_t, size_t>;

struct Slot {
    iocb cb{};
    char *host;
    size_t index;
};

class Copies {
public:
    Copies(uint32_t device, size_t limit, bool write)
        : write_(write), dst_(limit), src_(limit), sizes_(limit), capacities_(limit)
    {
        aclrtMemLocation npu{device, ACL_MEM_LOCATION_TYPE_DEVICE};
        aclrtMemLocation host{0, ACL_MEM_LOCATION_TYPE_HOST};
        attr_.srcLoc = write ? npu : host;
        attr_.dstLoc = write ? host : npu;
    }

    void append(const Slot &slot, const Vectors &addresses, const Vectors &lengths)
    {
        auto index = slot.index;
        char *host = slot.host;
        for (size_t j = 0; j < lengths[index].size(); ++j) {
            auto *device = reinterpret_cast<void *>(addresses[index][j]);
            dst_[count_] = write_ ? host : device;
            src_[count_] = write_ ? device : host;
            sizes_[count_] = capacities_[count_] = lengths[index][j];
            host += lengths[index][j];
            if (++count_ == sizes_.size()) {
                flush();
            }
        }
    }

    void flush()
    {
        if (!count_) {
            return;
        }
        size_t start = 0, failed = 0;
        auto rc = aclrtMemcpyBatch(dst_.data(), capacities_.data(), src_.data(), sizes_.data(),
                                   count_, &attr_, &start, 1, &failed);
        if (rc != ACL_SUCCESS) {
            throw std::runtime_error("aclrtMemcpyBatch failed at vector " + std::to_string(failed) +
                                     ", ACL error " + std::to_string(rc));
        }
        count_ = 0;
    }

private:
    bool write_;
    std::vector<void *> dst_, src_;
    std::vector<size_t> sizes_, capacities_;
    aclrtMemcpyBatchAttr attr_{};
    size_t count_ = 0;
};

class Context {
public:
    Context(uint32_t device, size_t depth, size_t batch, double timeout, size_t bytes,
            size_t copy_batch, std::vector<Range> ranges)
        : device_(device), depth_(depth), batch_(batch), timeout_(timeout), bytes_(bytes),
          copy_batch_(copy_batch), ranges_(std::move(ranges))
    {
        if (!depth || depth > kMaxDepth || !batch || batch > depth || !std::isfinite(timeout) ||
            timeout >= static_cast<double>(INT64_MAX) / kNsPerSecond || !bytes || bytes % kPage ||
            !copy_batch || copy_batch > kMaxCopies || ranges_.empty()) {
            throw std::invalid_argument("invalid libaio queue or staging configuration");
        }
        std::sort(ranges_.begin(), ranges_.end());
        for (const auto &[base, size] : ranges_) {
            if (!base || !size || size > UINTPTR_MAX - base) {
                throw std::invalid_argument("invalid KV storage range");
            }
        }
        host_.reset(static_cast<char *>(std::aligned_alloc(kPage, bytes)));
        if (!host_) {
            throw std::bad_alloc();
        }
        std::memset(host_.get(), 0, bytes);
        int rc = io_setup(depth, &ctx_);
        if (rc < 0) {
            throw std::system_error(-rc, std::generic_category(), "io_setup");
        }
    }

    ~Context() { drain(); }

    void close()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        drain();
        host_.reset();
    }

    std::vector<long> transfer(const std::vector<int> &fds, const Vectors &addresses,
                               const Vectors &lengths, bool write)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ctx_ || fds.size() != addresses.size() || fds.size() != lengths.size()) {
            throw std::invalid_argument("closed libaio context or invalid batch");
        }
        if (fds.empty()) {
            return {};
        }

        std::vector<size_t> payloads(fds.size());
        size_t stride = 0;
        for (size_t i = 0; i < fds.size(); ++i) {
            if (addresses[i].size() != lengths[i].size() || lengths[i].empty()) {
                throw std::invalid_argument("invalid KV vector count");
            }
            for (size_t j = 0; j < lengths[i].size(); ++j) {
                size_t len = lengths[i][j];
                if (!len || len > kMaxIoBytes - payloads[i] || !contains(addresses[i][j], len)) {
                    throw std::invalid_argument("invalid KV vector length or address outside cache storage");
                }
                payloads[i] += len;
            }
            stride = std::max(stride, aligned(payloads[i]));
        }
        if (stride > bytes_) {
            throw std::invalid_argument("KV block exceeds libaio_host_buffer_mib");
        }
        try {
            return run(fds, addresses, lengths, payloads, stride, write);
        } catch (...) {
            // A copy or wait can fail while other files still use this buffer.
            drain();
            throw;
        }
    }

private:
    static size_t aligned(size_t n) { return (n + kPage - 1) / kPage * kPage; }

    bool contains(uintptr_t addr, size_t len) const
    {
        auto it = std::upper_bound(ranges_.begin(), ranges_.end(), addr,
                                   [](uintptr_t ptr, const Range &range) { return ptr < range.first; });
        if (it == ranges_.begin()) {
            return false;
        }
        --it;
        return len <= it->second && addr - it->first <= it->second - len;
    }

    void drain()
    {
        if (ctx_) {
            io_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    std::vector<long> run(const std::vector<int> &fds, const Vectors &addresses, const Vectors &lengths,
                          const std::vector<size_t> &payloads, size_t stride, bool write)
    {
        const size_t count = std::min({depth_, bytes_ / stride, fds.size()});
        std::vector<Slot> slots(count);
        std::vector<Slot *> free;
        std::vector<io_event> events(count);
        std::vector<iocb *> ready;
        ready.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            slots[i].host = host_.get() + i * stride;
            free.push_back(&slots[i]);
        }
        Copies copies(device_, copy_batch_, write);
        std::vector<long> results(fds.size(), -ETIMEDOUT);
        size_t next = 0, pending = 0;
        while (next < fds.size() || !ready.empty() || pending) {
            while (next < fds.size() && !free.empty()) {
                Slot *slot = free.back();
                free.pop_back();
                slot->index = next;
                size_t payload = payloads[next];
                size_t bytes = aligned(payload);
                if (write) {
                    copies.append(*slot, addresses, lengths);
                    std::memset(slot->host + payload, 0, bytes - payload);
                    io_prep_pwrite(&slot->cb, fds[next], slot->host, bytes, 0);
                } else {
                    io_prep_pread(&slot->cb, fds[next], slot->host, bytes, 0);
                }
                slot->cb.data = slot;
                ready.push_back(&slot->cb);
                ++next;
            }
            // Finish D2H before the kernel can read a slot.
            copies.flush();
            if (!ready.empty()) {
                int rc = io_submit(ctx_, ready.size(), ready.data());
                if (rc > 0) {
                    pending += rc;
                    ready.erase(ready.begin(), ready.begin() + rc);
                } else if (rc == -EINTR) {
                    continue;
                } else if (!pending || (rc != -EAGAIN && rc != 0)) {
                    auto *slot = static_cast<Slot *>(ready.front()->data);
                    results[slot->index] = rc ? rc : -EIO;
                    free.push_back(slot);
                    ready.erase(ready.begin());
                    continue;
                }
            }

            timespec timeout{};
            if (timeout_ >= 0) {
                timeout.tv_sec = static_cast<time_t>(timeout_);
                timeout.tv_nsec = static_cast<long>((timeout_ - timeout.tv_sec) * kNsPerSecond);
            }
            int got = io_getevents(ctx_, std::min(batch_, pending), pending, events.data(),
                                   timeout_ < 0 ? nullptr : &timeout);
            if (got == -EINTR) {
                continue;
            }
            if (got < 0) {
                throw std::system_error(-got, std::generic_category(), "io_getevents");
            }
            if (!got) {
                drain();
                break;
            }
            pending -= got;
            for (int i = 0; i < got; ++i) {
                auto *slot = static_cast<Slot *>(events[i].data);
                const size_t index = slot->index;
                long res = events[i].res2 ? -EIO : static_cast<long>(events[i].res);
                results[index] = res;
                if (!write && res == static_cast<long>(aligned(payloads[index]))) {
                    copies.append(*slot, addresses, lengths);
                }
                free.push_back(slot);
            }
            // Finish H2D before the next refill can overwrite completed slots.
            copies.flush();
        }
        return results;
    }

    uint32_t device_;
    size_t depth_, batch_;
    double timeout_;
    size_t bytes_, copy_batch_;
    std::vector<Range> ranges_;
    std::unique_ptr<char, decltype(&std::free)> host_{nullptr, std::free};
    io_context_t ctx_ = nullptr;
    std::mutex mutex_;
};
} // namespace

PYBIND11_MODULE(ascend_store_libaio, m)
{
    py::class_<Context>(m, "Context")
        .def(py::init<uint32_t, size_t, size_t, double, size_t, size_t, std::vector<Range>>(),
             py::call_guard<py::gil_scoped_release>())
        .def("transfer", &Context::transfer, py::call_guard<py::gil_scoped_release>())
        .def("close", &Context::close, py::call_guard<py::gil_scoped_release>());
}
