// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#ifndef LIQUIDMCU_C_H
#define LIQUIDMCU_C_H
#include "lnn.h"

/* Non-owning handle. Keep the model, handle and writable arena disjoint.
 * Each stream must own its own arena. Do not copy a live handle. */
typedef struct {
    const uint8_t *bytes;
    size_t length;
    float *arena;
    lnn_info_t info;
} liquid_model_t;

static inline int32_t liquid_init(liquid_model_t *m, const uint8_t *bytes, size_t len,
                                  float *arena, size_t count) {
    if (!m) return LNN_BUFFER;
    m->bytes = NULL;
    int32_t rc = lnn_info(bytes, len, &m->info);
    if (rc) return rc;
    if (count < m->info.workspace) return LNN_SIZE;
    uintptr_t a = (uintptr_t)arena, b = (uintptr_t)bytes;
    if (a <= b ? b-a < m->info.workspace*sizeof(float) : a-b < len) return LNN_BUFFER;
    rc = lnn_reset(arena, m->info.workspace);
    if (rc) return rc;
    m->bytes = bytes;
    m->length = len;
    m->arena = arena;
    return LNN_OK;
}
static inline int32_t liquid_reset(liquid_model_t *m) {
    if (!m || !m->bytes) return LNN_BUFFER;
    return lnn_reset(m->arena, m->info.workspace);
}
static inline int32_t liquid_step(liquid_model_t *m, const float *x, size_t nx,
                                  float dt, float *y, size_t ny) {
    if (!m || !m->bytes) return LNN_BUFFER;
    return lnn_step(m->bytes, m->length, m->arena, m->info.workspace, x, nx, dt, y, ny);
}
#endif
