#include "lnn.h"
#include "cfc.h"
#include <stdio.h>
#include <string.h>

static uint8_t ram[sizeof weights];
static float work[1400];
static int train_demo(void) {
    const float x[]={.2f,-.1f,.4f, .3f,.1f,.5f, -.2f,.4f,.2f};
    const float dt[]={.01f,.03f,.02f}, target[]={.4f,-.2f,.3f,.1f,.2f,.1f};
    size_t n=0;
    const size_t p=(sizeof ram-12)/4;
    float loss=0,first=0;
    memcpy(ram,weights,sizeof ram);
    if(lnn_cfc_train_size(ram,sizeof ram,3,&n) || n>sizeof work/sizeof *work) return 1;
    for(int k=0;k<=10;k++){
        if(lnn_cfc_backward(ram,sizeof ram,x,9,dt,3,target,6,LNN_SQUARED,work,n,&loss)) return 2;
        if(!k) first=loss;
        if(k<10 && lnn_cfc_apply(ram,sizeof ram,work,p,.04f)) return 3;
    }
    size_t changed=0;
    for(size_t k=0;k<p;k++) if(memcmp(ram+12+4*k,weights+12+4*k,4))changed++;
    printf("CFC04 params=%u changed=%u work=%u initial=%.8f final=%.8f\n",
        (unsigned)p,(unsigned)changed,(unsigned)n,(double)first,(double)loss);
    return !(loss<first && changed>18 && memcmp(ram,weights,12)==0);
}
#ifdef ESP_PLATFORM
void app_main(void) {
    puts(train_demo() ? "FAIL LiquidMCU 0.4.0" : "PASS LiquidMCU 0.4.0");
}
#else
int main(void){return train_demo();}
#endif
