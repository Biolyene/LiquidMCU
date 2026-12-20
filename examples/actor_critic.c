/* Compile with C11 or C++11 on little-endian targets. */
#ifdef __cplusplus
#include "LiquidMCU.hpp"
#else
#include "lnn.h"
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>

int main(void){
    uint8_t model[68]={'C','F','C','1',1,0,1,0,1,0,0,0};
    float one=1.f;
    memcpy(model+16,&one,4);
    memcpy(model+28,&one,4);
    float q[3]={0},state[1]={0},work[64]={0},dt[6],rows[30];
    for(int k=0;k<6;k++){
        float s=k<3?-1.f:1.f, a=(float)(k%3-1), d=a-.5f*s;
        const float row[]={s,a,-d*d,0,s};
        memcpy(rows+5*k,row,sizeof row);dt[k]=.1f;
    }
    lnn_ac_config_t cfg={{LNN_READOUT,LNN_SGD,0,0},1e-5f,1};
    lnn_ac_size_t size;
    float mse=0;
    if(lnn_ac_size(model,sizeof model,6,cfg,&size) ||
       size.row!=5 || size.critic!=3 || size.persistent!=1 || size.scratch>64)return 1;
#ifdef __cplusplus
    LiquidActorCritic agent(model,sizeof model,6,cfg,q,3,state,1,work,64);
    if(agent.train(rows,30,dt,6,1.f,mse))return 2;
#else
    if(lnn_ac_train(model,sizeof model,rows,30,dt,6,cfg,1,q,3,state,1,work,64,&mse))return 2;
    assert(lnn_ac_train(model,sizeof model,rows,30,dt,6,cfg,1,q,3,state,1,work,64,q)==LNN_BUFFER);
#endif
    float buf[3]={0},u=0;
    if(lnn_step(model,sizeof model,buf,3,&one,1,.1f,&u,1))return 3;
    printf("TD MSE %.7f action %.7f\n",(double)mse,(double)u);
    return !(fabsf(u-.5f)<1.e-4f);
}
