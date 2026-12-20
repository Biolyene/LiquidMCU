/* Host and ESP32-P4 use identical 8-frame windows and initial weights.
 * No serial, logging, sorting or allocation inside the timed region. */
#include "lnn.h"
#include "cfc.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#ifdef ESP_PLATFORM
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
static double now_us(void) {return (double)esp_timer_get_time();}
#elif defined(_WIN32)
#include <windows.h>
static double now_us(void) {
    LARGE_INTEGER f,t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1e6*(double)t.QuadPart/(double)f.QuadPart;
}
#else
#include <time.h>
static double now_us(void){return 1e6*clock()/CLOCKS_PER_SEC;}
#endif

enum { T=8, WARMUP=8, RUNS=101 };
static const float x[T*3]={.2f,-.1f,.4f, .3f,.1f,.5f, -.2f,.4f,.2f, .3f,-.4f,.2f,
                            .1f,.7f,-.3f, -.1f,.2f,.6f, .2f,-.3f,.1f, .2f,.2f,.1f};
static const float dt[T]={.01f,.03f,.02f,.01f,.02f,.03f,.01f,.02f};
static const float y[T*2]={.4f,-.2f,.3f,.1f,.2f,.1f,.3f,.2f,.1f,.4f,.2f,.3f,.1f,-.2f,.3f,.1f};
static uint8_t ram[sizeof weights], reference[sizeof weights];
static float state[1166],work[1012],ref_h[LIQUID_H],times[RUNS];
static int run(const char *name,lnn_config_t cfg,int compare) {
    memcpy(ram,weights,sizeof ram);
    memset(state,0,sizeof state);
    lnn_window_size_t s;
#ifdef LNN_BASELINE_04
    (void)cfg;
    s.persistent=0;
    s.parameters=(sizeof ram-12)/4;
    if(lnn_cfc_train_size(ram,sizeof ram,T,&s.scratch) || s.scratch>sizeof work/sizeof *work)return 1;
#else
    if (lnn_cfc_window_size(ram,sizeof ram,T,cfg,&s) ||
        s.persistent>sizeof state/sizeof *state || s.scratch>sizeof work/sizeof *work) return 1;
#endif
    float loss=0,first=0;
    for(int j=-WARMUP;j<RUNS;j++){
        if(compare==3) memset(state,0,LIQUID_H*sizeof(float)); // independent windows
        double start=now_us();
#ifdef LNN_BASELINE_04
        int rc=lnn_cfc_backward(ram,sizeof ram,x,T*3,dt,T,y,T*2,LNN_SQUARED,work,s.scratch,&loss);
        if(!rc)rc=lnn_cfc_apply(ram,sizeof ram,work,s.parameters,.002f);
#else
        int rc=lnn_cfc_train_window(ram,sizeof ram,x,T*3,dt,T,y,T*2,LNN_SQUARED,
                                   cfg,.002f,state,s.persistent,work,s.scratch,&loss);
#endif
        float us=(float)(now_us()-start);
        if(rc || !isfinite(loss))return 2;
        if(j==-WARMUP) first=loss;
        if(j>=0){
            int k=j;
            while(k>0 && times[k-1]>us){times[k]=times[k-1];k--;}
            times[k]=us;
        }
    }
    printf("%s P=%u scratch_B=%u persistent_B=%u p50_us=%.2f p95_us=%.2f first=%.8f last=%.8f\n",
        name,(unsigned)s.parameters,(unsigned)(4*s.scratch),(unsigned)(4*s.persistent),
        (double)times[50],(double)times[95],(double)first,(double)loss);
    if(compare==1){
        memcpy(reference,ram,sizeof ram);
        memcpy(ref_h,state,sizeof ref_h);
    }
    if(compare==2 && (memcmp(reference,ram,sizeof ram) || memcmp(ref_h,state,sizeof ref_h)))return 3;
    if(compare==3) {
        unsigned checksum=2166136261u;
        for(size_t k=0;k<sizeof ram;k++)checksum=(checksum^ram[k])*16777619u;
        printf("weights_fnv32=%08x\n",checksum);
    }
    return !(loss<first);
}
static int benchmark(void){
#ifdef LNN_BASELINE_04
    return run("v04-zero",(lnn_config_t){0},3);
#else
    return run("cached-zero",(lnn_config_t){LNN_FULL,LNN_SGD,1,0},3)
        || run("full",(lnn_config_t){LNN_FULL,LNN_SGD,0,0},1)
        || run("cached",(lnn_config_t){LNN_FULL,LNN_SGD,1,0},2)
        || run("readout",(lnn_config_t){LNN_READOUT,LNN_SGD,0,0},0)
        || run("cell",(lnn_config_t){LNN_CELL,LNN_SGD,1,0},0)
        || run("cell+readout",(lnn_config_t){LNN_CELL_READOUT,LNN_SGD,1,0},0)
        || run("clip",(lnn_config_t){LNN_FULL,LNN_SGD,1,.1f},0)
        || run("momentum",(lnn_config_t){LNN_FULL,LNN_MOMENTUM,1,.1f},0)
        || run("adam",(lnn_config_t){LNN_FULL,LNN_ADAM,1,.1f},0);
#endif
}
#ifdef ESP_PLATFORM
void app_main(void){
    printf("LiquidMCU benchmark cpu_MHz=%d T=%d N=%d\n",esp_clk_cpu_freq()/1000000,T,RUNS);
    puts(benchmark()?"FAIL window":"PASS window");
}
#else
int main(void){int rc=benchmark();puts(rc?"FAIL window":"PASS window");return rc;}
#endif
