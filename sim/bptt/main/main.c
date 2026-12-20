// Physical P4 running the RAM-only cart-pole experiment. No physical motor outputs.
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include "sdkconfig.h"
#ifndef CONFIG_APP_BUILD_TYPE_RAM
#error "This experiment runs in RAM only"
#endif
#include <string.h>
#include "driver/uart.h"
#include "esp_chip_info.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
#include "cfc.h"

// Private ABI of liquid_core::bptt. All storage is static, including the tape.
typedef struct { float w[578], grad[578], h[8]; } Trainer;
typedef struct { float xh[11], target[2]; } Sample;
extern int bp_load(Trainer *, const uint8_t *, size_t);
extern int bp_step(Trainer *, const float *, Sample *, float *);
extern int bp_train(Trainer *, const Sample *, size_t, int, float *);
static Trainer net;
static Sample tape[1000];
static int updates, window=8, full=1, expected, phase=-1;
static int restart(void) {
    updates=0;
    expected=0;
    phase=-1;
    return bp_load(&net,weights,sizeof weights);
}
static void report(void) {
    unsigned changed[6]={0};
    for (int i=0;i<578;i++) {
        int group=i<144 ? 0 : i>=560 ? 5 : 1+((i-144)%52)/13;
        if (memcmp(&net.w[i],weights+12+i*4,4)) changed[group]++;
    }
    esp_chip_info_t chip;
    esp_chip_info(&chip);
    printf("LIQUID-HIL 2 P4 %u %u %u %u %u %d %d",(unsigned)chip.revision,
        (unsigned)esp_clk_cpu_freq(),(unsigned)(sizeof(net)+sizeof(tape)),
        (unsigned)updates,(unsigned)(esp_timer_get_time()/1000),window,full);
    for(int i=0;i<6;i++) printf(" %u",changed[i]);
    putchar('\n');
}
static float clamp(float x,float lim) { return fmaxf(-lim,fminf(x,lim)); }

// S frame cart speed angle omega mode force_label. SI x 10000 except frame and mode.
// 0 = frozen baseline, 1 = learn, 2 = evaluate retained weights without labels.
static int control(const char *line) {
    int n,p,v,a,w,mode,label;
    if (sscanf(line,"S %d %d %d %d %d %d %d",&n,&p,&v,&a,&w,&mode,&label)!=7
        || n<0 || mode<0 || mode>2 || label < -10000 || label > 10000
        || (mode!=1 && label!=0)) return -1;
    if (n>=1000) return -1;
    if (n==0) {
        if (mode==2) {
            if (phase!=1 || expected!=1000 || updates!=1000/window) return -2;
            memset(net.h,0,sizeof net.h);
        } else if (restart()) return -3;
        expected=0;
        phase=mode;
    }
    if (n!=expected || phase!=mode) return -2;
    float x=p*.0001f,dx=v*.0001f,theta=a*.0001f,omega=w*.0001f;
    const float obs[]={clamp(2*theta,1),clamp(.25f*omega,1),clamp(x,1)};
    float y[2],loss=0;
    Sample *sample=&tape[n%window];
    uint32_t t0=esp_cpu_get_cycle_count(), learn_cycles=0;
    if (bp_step(&net,obs,sample,y)) return -4;
    uint32_t infer_cycles=esp_cpu_get_cycle_count()-t0;
    // Compute the command BEFORE looking at the label.
    float delta=clamp(2*y[0]+y[1],1.5f);
    float force=clamp(2*x+4*dx+45*theta+9*omega+delta,15);
    if (mode==1) {
        // Calibrate a persistent horizontal disturbance. 2*y0 + y1 should cancel it.
        const float t=-(float)label/30000.f;
        sample->target[0]=sample->target[1]=t;
        if ((n+1)%window==0) {
            t0=esp_cpu_get_cycle_count();
            if (bp_train(&net,tape,window,full,&loss)) return -5;
            learn_cycles=esp_cpu_get_cycle_count()-t0;
            updates++;
        }
    }
    expected++;
    printf("A %d %d %d %d %d %d %d %d",n,(int)(force*10000),(int)(delta*10000),
        (int)(y[0]*10000),(int)(y[1]*10000),updates,
        (int)(net.w[560]*1000000),(int)(loss*1000000));
    printf(" %u %u",(unsigned)infer_cycles,(unsigned)learn_cycles);
    putchar('\n');
    return 0;
}
void app_main(void) {
    setvbuf(stdout,NULL,_IONBF,0);
    if (restart()) { puts("ERR init"); return; }
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0,460800));
    ESP_ERROR_CHECK(uart_set_rx_timeout(UART_NUM_0,2));
    char line[96];
    size_t len=0;
    for (;;) {
        uint8_t c;
        if (uart_read_bytes(UART_NUM_0,&c,1,portMAX_DELAY)!=1) continue;
        if (c=='\n') {
            line[len]=0;
            if (len==1 && line[0]=='?') {
                report();
                len=0;
                continue;
            }
            int w,f;
            if (sscanf(line,"W %d %d",&w,&f)==2 && (w==8 || w==1000 || w==1) && (f==0 || f==1)) {
                window=w;
                full=f;
                if (restart()) puts("ERR load");
                else report();
                len=0;
                continue;
            }
            int rc=control(line);
            if (rc) printf("ERR %d\n",rc);
            len=0;
        } else if (c!='\r' && len<sizeof(line)-1) line[len++]=(char)c;
    }
}
