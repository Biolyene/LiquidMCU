// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#pragma once
#include "lnn.hpp"

// Work is in floats. Generated headers supply LIQUID_WORK.
template<size_t I, size_t H, size_t O, size_t Work>
class LiquidCfC : public lnn::Network<I,H,O,Work> {
    using Base = lnn::Network<I,H,O,Work>;
public:
    template<size_t N>
    explicit LiquidCfC(const uint8_t (&data)[N])
      : Base(data, N >= 4 && data[0]=='C' && data[1]=='F' && data[2]=='C' && data[3]=='1' ? N : 0) {}
};
// Trainable readout for either model format. Work is the inference float count.
template<size_t I, size_t H, size_t O, size_t Work>
class LiquidOnline {
    static_assert(I && H && O && I<=4096 && H<=4096 && O<=4096, "bad shape");
    const uint8_t *blob_;
    size_t bytes_;
    float work_[LNN_ONLINE_FLOATS(Work,H,O)];
    int32_t status_;
public:
    template<size_t N>
    explicit LiquidOnline(const uint8_t (&data)[N]) : blob_(data), bytes_(N) {
        lnn_info_t s;
        status_ = lnn_info(data, N, &s);
        if (!status_ && (I!=s.inputs || H!=s.hidden || O!=s.outputs || Work!=s.workspace))
            status_ = LNN_SIZE;
        if (!status_) status_ = restart();
    }
    int32_t status() const { return status_; }
    int32_t reset() { return status_ ? status_ : lnn_reset(work_,Work+1); }
    int32_t restart() {
        return status_ ? status_ : lnn_online_init(blob_,bytes_,work_,LNN_ONLINE_FLOATS(Work,H,O));
    }
    int32_t step(const float (&x)[I], float dt, float (&y)[O]) {
        return status_ ? status_ : lnn_online_step(blob_,bytes_,work_,LNN_ONLINE_FLOATS(Work,H,O),x,I,dt,y,O);
    }
    int32_t learn(const float (&target)[O], float lr, float &loss) {
        return status_ ? status_ : lnn_learn(blob_,bytes_,work_,LNN_ONLINE_FLOATS(Work,H,O),target,O,lr,&loss);
    }
};

// Borrow both buffers. One successful backward authorizes one update.
class LiquidTrainer {
    uint8_t *blob_;
    size_t bytes_;
    float *work_;
    size_t count_;
    bool ready_ = false;
public:
    LiquidTrainer(uint8_t *blob,size_t bytes,float *work,size_t count)
        : blob_(blob),bytes_(bytes),work_(work),count_(count) {}
    int32_t backward(const float *x,size_t nx,const float *dt,size_t steps,
                     const float *signal,size_t ns,float &result,int32_t mode=LNN_SQUARED) {
        int32_t rc=lnn_cfc_backward(blob_,bytes_,x,nx,dt,steps,signal,ns,mode,work_,count_,&result);
        ready_ = rc==0;
        return rc;
    }
    int32_t apply(float lr) {
        if (!ready_) return LNN_STATE;
        int32_t rc=lnn_cfc_apply(blob_,bytes_,work_,(bytes_-12)/4,lr);
        if (!rc) ready_=false;
        return rc;
    }
};

// Construct once per stream with initialized buffers. reset() starts a new
// episode. restart() also discards optimizer history, preserving the weights.
class LiquidWindow {
    uint8_t *blob_;
    size_t bytes_, limit_;
    lnn_config_t cfg_;
    float *state_, *work_;
    lnn_window_size_t size_{};
    size_t hidden_ = 0;
    int32_t status_;
public:
    LiquidWindow(uint8_t *blob,size_t bytes,size_t limit,lnn_config_t cfg,
                 float *state,size_t np,float *work,size_t n)
        : blob_(blob),bytes_(bytes),limit_(limit),cfg_(cfg),state_(state),work_(work) {
        status_=lnn_cfc_window_size(blob_,bytes_,limit_,cfg_,&size_);
        if (!status_ && (np<size_.persistent || n<size_.scratch)) status_=LNN_SIZE;
        if (!status_ && (!state || !work)) status_=LNN_BUFFER;
        if (!status_) {
            lnn_info_t info;
            status_=lnn_info(blob_,bytes_,&info);
            if (!status_) {
                hidden_=info.hidden;
                status_=restart();
            }
        }
    }
    int32_t status() const { return status_; }
    int32_t reset() { return status_ ? status_ : lnn_reset(state_,hidden_); }
    int32_t restart() { return status_ ? status_ : lnn_reset(state_,size_.persistent); }
    int32_t train(const float *x,size_t nx,const float *dt,size_t steps,
                  const float *signal,size_t ns,float lr,float &loss,int32_t mode=LNN_SQUARED) {
        if (status_) return status_;
        if (steps>limit_) return LNN_SIZE;
        return lnn_cfc_train_window(blob_,bytes_,x,nx,dt,steps,signal,ns,mode,cfg_,lr,
                                   state_,size_.persistent,work_,size_.scratch,&loss);
    }
};

// Borrow disjoint initialized arrays. Keep optimizer and Q across windows.
class LiquidActorCritic {
    uint8_t *blob_;
    size_t bytes_, limit_;
    lnn_ac_config_t cfg_;
    float *critic_, *state_, *scratch_;
    lnn_ac_size_t size_{};
    int32_t rc_;
public:
    LiquidActorCritic(uint8_t *blob,size_t bytes,size_t limit,lnn_ac_config_t cfg,
                      float *critic,size_t nq,float *state,size_t np,float *scratch,size_t n)
      : blob_(blob),bytes_(bytes),limit_(limit),cfg_(cfg),critic_(critic),state_(state),scratch_(scratch) {
        rc_=lnn_ac_size(blob,bytes,limit,cfg,&size_);
        if (!rc_ && (!critic || !state || !scratch)) rc_=LNN_BUFFER;
        if (!rc_ && (nq<size_.critic || np<size_.persistent || n<size_.scratch)) rc_=LNN_SIZE;
    }
    int32_t status() const { return rc_; }
    int32_t train(const float *rows,size_t nr,const float *dt,size_t t,float lr,float &td) {
        if(rc_) return rc_;
        if(t>limit_) return LNN_SIZE;
        return lnn_ac_train(blob_,bytes_,rows,nr,dt,t,cfg_,lr,critic_,size_.critic,
                            state_,size_.persistent,scratch_,size_.scratch,&td);
    }
};
