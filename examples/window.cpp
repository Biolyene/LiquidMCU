#include "LiquidMCU.hpp"
#include "cfc.h"
#include <cstdio>
#include <cstring>
static uint8_t ram[sizeof weights];
static float persistent[1166], work[782];
int main(){
    memcpy(ram,weights,sizeof ram);
    const lnn_config_t cfg={LNN_FULL,LNN_ADAM,1,.1f};
    LiquidWindow net(ram,sizeof ram,3,cfg,persistent,1166,work,782);
    const float x[]={.2f,-.1f,.4f, .3f,.1f,.5f, -.2f,.4f,.2f};
    const float dt[]={.01f,.03f,.02f}, target[]={.4f,-.2f,.3f,.1f,.2f,.1f};
    float loss=0,first=0;
    if(net.status())return 1;
    for(int k=0;k<20;k++){
        if(net.train(x,9,dt,3,target,6,.002f,loss))return 2;
        if(!k)first=loss;
    }
    std::printf("C++ Adam %.8f -> %.8f\n",(double)first,(double)loss);
    if(net.reset() || persistent[0]!=0 || persistent[1165]<=0)return 3;
    if(net.restart() || persistent[1165]!=0)return 4;
    return !(loss<first);
}
