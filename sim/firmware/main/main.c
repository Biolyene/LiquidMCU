// ESP-EMU or a real P4 running the RAM-only cart-pole experiment. No physical motor outputs.
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include "sdkconfig.h"
#ifdef CONFIG_APP_BUILD_TYPE_RAM
#include "driver/uart.h"
#include "esp_chip_info.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
#else
#include "esp_rom_serial_output.h"
#endif
#include "lnn.h"
#include "cfc.h"

enum { CAP = LNN_ONLINE_FLOATS(LIQUID_WORK,LIQUID_H,LIQUID_O) };
static float arena[CAP];
static int updates;
static float clamp(float x,float lim) { return fmaxf(-lim,fminf(x,lim)); }

// S frame cart speed angle omega mode force_label. SI x 10000 except frame and mode.
// 0 = frozen baseline, 1 = learn, 2 = evaluate retained weights without labels.
static int control(const char *line) {
    int n,p,v,a,w,mode,label;
    if (sscanf(line,"S %d %d %d %d %d %d %d",&n,&p,&v,&a,&w,&mode,&label)!=7
        || n<0 || mode<0 || mode>2 || label < -10000 || label > 10000
        || (mode!=1 && label!=0)) return -1;
    if (n==0) {
        if (mode==2) {
            if (lnn_reset(arena,LIQUID_WORK+1)) return -2;
        } else {
            if (lnn_online_init(weights,sizeof weights,arena,CAP)) return -3;
            updates=0;
        }
    }
    float x=p*.0001f,dx=v*.0001f,theta=a*.0001f,omega=w*.0001f;
    const float obs[]={clamp(2*theta,1),clamp(.25f*omega,1),clamp(x,1)};
    float y[2],loss=0;
#ifdef CONFIG_APP_BUILD_TYPE_RAM
    uint32_t t0=esp_cpu_get_cycle_count(), learn_cycles=0;
#endif
    if (lnn_online_step(weights,sizeof weights,arena,CAP,obs,3,.01f,y,2)) return -4;
#ifdef CONFIG_APP_BUILD_TYPE_RAM
    uint32_t infer_cycles=esp_cpu_get_cycle_count()-t0;
#endif
    // Compute the command BEFORE looking at the label.
    float delta=clamp(2*y[0]+y[1],1.5f);
    float force=clamp(2*x+4*dx+45*theta+9*omega+delta,15);
    if (mode==1) {
        // Calibrate a persistent horizontal disturbance. 2*y0 + y1 should cancel it.
        const float t=-(float)label/30000.f;
        const float target[]={t,t};
#ifdef CONFIG_APP_BUILD_TYPE_RAM
        t0=esp_cpu_get_cycle_count();
#endif
        if (lnn_learn(weights,sizeof weights,arena,CAP,target,2,.04f,&loss)) return -5;
#ifdef CONFIG_APP_BUILD_TYPE_RAM
        learn_cycles=esp_cpu_get_cycle_count()-t0;
#endif
        updates++;
    }
    printf("A %d %d %d %d %d %d %d %d",n,(int)(force*10000),(int)(delta*10000),
        (int)(y[0]*10000),(int)(y[1]*10000),updates,
        (int)(arena[LIQUID_WORK+1]*1000000),(int)(loss*1000000));
#ifdef CONFIG_APP_BUILD_TYPE_RAM
    printf(" %u %u",(unsigned)infer_cycles,(unsigned)learn_cycles);
#endif
    putchar('\n');
    return 0;
}
void app_main(void) {
    setvbuf(stdout,NULL,_IONBF,0);
    if (lnn_online_init(weights,sizeof weights,arena,CAP)) { puts("ERR init"); return; }
#ifdef CONFIG_APP_BUILD_TYPE_RAM
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0,460800));
    ESP_ERROR_CHECK(uart_set_rx_timeout(UART_NUM_0,2));
#else
    puts("P4 SGD READY");
#endif
    char line[96];
    size_t len=0;
    for (;;) {
        uint8_t c;
#ifdef CONFIG_APP_BUILD_TYPE_RAM
        if (uart_read_bytes(UART_NUM_0,&c,1,portMAX_DELAY)!=1) continue;
#else
        if (esp_rom_output_rx_one_char(&c)!=0) continue;
#endif
        if (c=='\n') {
            line[len]=0;
#ifdef CONFIG_APP_BUILD_TYPE_RAM
            if (len==1 && line[0]=='?') {
                esp_chip_info_t chip;
                esp_chip_info(&chip);
                printf("LIQUID-HIL 1 P4 %u %u %u %u %u\n",(unsigned)chip.revision,
                    (unsigned)esp_clk_cpu_freq(),(unsigned)sizeof(arena),
                    (unsigned)updates,(unsigned)(esp_timer_get_time()/1000));
                len=0;
                continue;
            }
#endif
            int rc=control(line);
            if (rc) printf("ERR %d\n",rc);
            len=0;
        } else if (c!='\r' && len<sizeof(line)-1) line[len++]=(char)c;
    }
}
