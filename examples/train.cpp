#include "LiquidMCU.hpp"
#include "cfc.h"
#include <cassert>
#include <cstdio>
#include <cstring>
static uint8_t ram[sizeof weights];
static float work[1400];
int main(){
    memcpy(ram,weights,sizeof ram);
    LiquidTrainer net(ram,sizeof ram,work,1400);
    const float x[]={.2f,-.1f,.4f, .3f,.1f,.5f, -.2f,.4f,.2f};
    const float dt[]={.01f,.03f,.02f}, target[]={.4f,-.2f,.3f,.1f,.2f,.1f};
    float loss=0,first=0;
    for(int k=0;k<=10;k++){
        if(net.backward(x,9,dt,3,target,6,loss))return 1;
        if(!k) first=loss;
        if(k<10 && net.apply(.04f))return 2;
    }
    printf("C++ initial=%.8f final=%.8f\n",(double)first,(double)loss);
    return !(loss<first);
}
