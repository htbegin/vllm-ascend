// SPDX-License-Identifier: Apache-2.0
// Host test only. Exercise the actual file queue with CPU memory on both sides.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

constexpr int ACL_SUCCESS = 0;
enum aclrtMemLocationType { ACL_MEM_LOCATION_TYPE_HOST, ACL_MEM_LOCATION_TYPE_DEVICE };
struct aclrtMemLocation {
    uint32_t id;
    aclrtMemLocationType type;
};
struct aclrtMemcpyBatchAttr {
    aclrtMemLocation dstLoc, srcLoc;
};

inline int aclrtMemcpyBatch(void **dst, size_t *caps, void **src, size_t *sizes, size_t count,
                            aclrtMemcpyBatchAttr *attr, size_t *indexes, size_t attrs, size_t *)
{
    if (!count || count > 3 || attrs != 1 || indexes[0] || attr->srcLoc.type == attr->dstLoc.type) {
        return 1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (caps[i] < sizes[i]) {
            return 2;
        }
        std::memcpy(dst[i], src[i], sizes[i]);
    }
    return ACL_SUCCESS;
}
