// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#ifndef LNN_MCU_H
#define LNN_MCU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { LNN_OK = 0, LNN_BUFFER = -1, LNN_FORMAT = -2,
       LNN_SIZE = -3, LNN_NUMERIC = -4, LNN_STATE = -5 };

/* LTC only. For CfC use lnn_info.workspace or LIQUID_WORK. */
#define LNN_WORK_FLOATS(hidden, outputs) (3u * (hidden) + (outputs))
typedef struct {
    size_t inputs, hidden, outputs, substeps, workspace;
} lnn_info_t;

/* blob length is in bytes. All other lengths count float elements.
 * Supply valid, non-null, naturally aligned buffers. Writable buffers must
 * not overlap any other argument. Keep the model unchanged across steps. */
int32_t lnn_info(const uint8_t *blob, size_t bytes, lnn_info_t *info);
/* Zero the whole workspace before the first call and between sequences. */
int32_t lnn_reset(float *work, size_t n);
/* dt in seconds, n >= info.workspace. ni and no must match exactly.
 * One workspace per stream. On failure, state and output are unchanged. */
int32_t lnn_step(const uint8_t *blob, size_t bytes, float *work, size_t n,
                 const float *input, size_t ni, float dt, float *output, size_t no);

/* W is the original inference workspace. Online arenas contain W floats,
 * one ready flag, then O rows of [bias, H weights]. Initialize before use.
 * To forget state only, lnn_reset(work, W+1). Never mix plain and online step.
 * One SGD update per successful prediction. loss = 0.5 * sum(error^2) before SGD.
 * All writable buffers must be disjoint from each other and from inputs. */
#define LNN_ONLINE_FLOATS(W,H,O) ((W)+1u+((H)+1u)*(O))
int32_t lnn_online_init(const uint8_t *blob,size_t bytes,float *work,size_t n);
int32_t lnn_online_step(const uint8_t *blob,size_t bytes,float *work,size_t n,
                        const float *input,size_t ni,float dt,float *output,size_t no);
int32_t lnn_learn(const uint8_t *blob,size_t bytes,float *work,size_t n,
                  const float *target,size_t nt,float lr,float *loss);

/* Full CFC1 BPTT. t positive timesteps, x[t][I], signal[t][O], dt[t].
 * Always starts from zero hidden state. Work is output only. Its first
 * (bytes-12)/4 floats are parameter gradients in CFC1 order on success.
 * Squared: mean over time of half SSE. Upstream: exact VJP with signal=dL/dy,
 * result=sum(y*signal). Discard work on error. Apply only to a RAM copy. */
enum { LNN_SQUARED=0, LNN_UPSTREAM=1 };
int32_t lnn_cfc_train_size(const uint8_t *blob,size_t bytes,size_t t,size_t *floats);
int32_t lnn_cfc_backward(const uint8_t *blob,size_t bytes,const float *x,size_t nx,
    const float *dt,size_t t,const float *signal,size_t ns,int32_t mode,
    float *work,size_t n,float *result);
int32_t lnn_cfc_apply(uint8_t *blob,size_t bytes,const float *grad,size_t params,float lr);

/* Stateful truncated BPTT for CFC1. Zero config selects full SGD, no cache
 * or clipping. cache is 0/1. clip is a global L2 limit (0 disables it). */
enum { LNN_FULL=0, LNN_READOUT=1, LNN_CELL=2, LNN_CELL_READOUT=3 };
enum { LNN_SGD=0, LNN_MOMENTUM=1, LNN_ADAM=2 };
typedef struct {
    uint32_t trainable, optimizer, cache;
    float clip;
} lnn_config_t;
typedef struct {
    size_t scratch, persistent, parameters;
} lnn_window_size_t;
int32_t lnn_cfc_window_size(const uint8_t *blob,size_t bytes,size_t t,
    lnn_config_t config,lnn_window_size_t *sizes);
/* Initialize both float buffers before first use. Supply exactly sizes.persistent
 * zeroed floats, then reuse them for the same stream and optimizer/selection.
 * To reset only the hidden state, zero the first H persistent values.
 * Scratch capacity >= sizes.scratch. Its first sizes.parameters entries hold
 * raw selected gradients after success. On error discard scratch. Model,
 * persistent state and result are unchanged. x, dt and signal as for backward. */
int32_t lnn_cfc_train_window(uint8_t *blob,size_t bytes,const float *x,size_t nx,
    const float *dt,size_t t,const float *signal,size_t ns,int32_t mode,
    lnn_config_t config,float lr,float *persistent,size_t np,
    float *scratch,size_t n,float *result);

/* Fitted quadratic TD critic + deterministic continuous CfC actor.
 * rows[t][2*I+O+2] = {state[I], applied_action[O], reward, discount, next_state[I]}.
 * natural=1 selects independent readout replay. Otherwise one continuous window.
 * Initialize all arrays before use, keep writable regions disjoint, start critic and
 * state at zero. On failure only scratch may change. Sizes count floats. */
typedef struct { lnn_config_t train; float ridge; uint32_t natural; } lnn_ac_config_t;
typedef struct { size_t row,critic,persistent,scratch; } lnn_ac_size_t;
int32_t lnn_ac_size(const uint8_t *blob,size_t bytes,size_t t,lnn_ac_config_t cfg,lnn_ac_size_t *out);
int32_t lnn_ac_train(uint8_t *blob,size_t bytes,const float *rows,size_t nr,const float *dt,size_t t,
    lnn_ac_config_t cfg,float lr,float *critic,size_t nc,float *state,size_t np,
    float *scratch,size_t n,float *td_mse);
int32_t lnn_ac_explore(uint32_t *seed,const float *mean,size_t n,float radius,float *out);

#ifdef __cplusplus
}
#endif
#endif
