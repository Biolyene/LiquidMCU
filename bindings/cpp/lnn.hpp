// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#ifndef LNN_MCU_HPP
#define LNN_MCU_HPP
#include "lnn.h"
namespace lnn {
// No heap, exceptions or C++ runtime required. The model must outlive this object.
template<size_t I, size_t H, size_t O, size_t Work=LNN_WORK_FLOATS(H,O)>
class Network {
    static_assert(I && H && O && I<=4096 && H<=4096 && O<=4096, "bad shape");
    const uint8_t *data_;
    size_t bytes_;
    float work_[Work] = {};
    int32_t status_;
public:
    Network(const uint8_t *data, size_t bytes) : data_(data), bytes_(bytes) {
        lnn_info_t info;
        status_ = lnn_info(data, bytes, &info);
        if (!status_ && (info.inputs!=I || info.hidden!=H || info.outputs!=O || info.workspace>Work))
            status_ = LNN_SIZE;
    }
    int32_t status() const { return status_; }
    void reset() { lnn_reset(work_, Work); }
    int32_t step(const float (&x)[I], float dt, float (&y)[O]) {
        if (status_) return status_;
        return lnn_step(data_, bytes_, work_, Work, x, I, dt, y, O);
    }
};
}
#endif
