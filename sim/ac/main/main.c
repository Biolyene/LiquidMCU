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

_Alignas(8) static unsigned char agent[16384];
extern size_t ac_reset(void *,uint32_t);
extern void ac_begin(void *,int);
extern int ac_observe(void *,size_t,const int *,int *);
extern uint32_t ac_param(const void *,size_t);
static size_t used;
static int active;

static void command(const char *line) {
    int n,q[4],answer[4];
    unsigned seed;
    char tail;
    if (!strcmp(line,"?")) {
        esp_chip_info_t chip;
        esp_chip_info(&chip);
        printf("AC1 P4 %u %u %u %u\n",(unsigned)chip.revision,
            (unsigned)esp_clk_cpu_freq(),(unsigned)used,(unsigned)(esp_timer_get_time()/1000));
    } else if (sscanf(line,"R %u %c",&seed,&tail)==1) {
        used=ac_reset(agent,seed);
        active=0;
        puts("OK");
    } else if (!strcmp(line,"B 1") || !strcmp(line,"B 0")) {
        ac_begin(agent,line[2]=='1');
        active=1;
        puts("OK");
    } else if (sscanf(line,"P %d %c",&n,&tail)==1 && n>=0 && n<147) {
        printf("P %d",n);
        for(int j=n;j<n+12 && j<147;j++) printf(" %08x",(unsigned)ac_param(agent,j));
        putchar('\n');
    } else if (active && sscanf(line,"O %d %d %d %d %d %c",&n,q,q+1,q+2,q+3,&tail)==5) {
        uint32_t t=esp_cpu_get_cycle_count();
        int rc=ac_observe(agent,n,q,answer);
        uint32_t cycles=esp_cpu_get_cycle_count()-t;
        if(rc) { active=0;printf("ERR %d\n",rc);return; }
        active=!answer[3];
        printf("A %d %d %d %d %d %u\n",n,answer[0],answer[1],answer[2],answer[3],(unsigned)cycles);
    } else puts("ERR command");
}

void app_main(void) {
    setvbuf(stdout,NULL,_IONBF,0);
    used=ac_reset(agent,1);
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0,1024,0,0,NULL,0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0,460800));
    ESP_ERROR_CHECK(uart_set_rx_timeout(UART_NUM_0,2));
    char line[96];
    size_t len=0;
    for (;;) {
        uint8_t c;
        if (uart_read_bytes(UART_NUM_0,&c,1,portMAX_DELAY)!=1) continue;
        if(c=='\n'){
            if(len<sizeof line){line[len]=0;command(line);}
            else puts("ERR overflow");
            len=0;
        } else if(c!='\r' && len<sizeof line) line[len++]=c;
    }
}
