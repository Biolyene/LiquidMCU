// P4 RAM-only hardware-in-the-loop. UART0 is the only peripheral used.
#include "agent.h"
#include <math.h>
#include <string.h>
#include "driver/uart.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_private/esp_clk.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#if !CONFIG_APP_BUILD_TYPE_PURE_RAM_APP
#error Use pure RAM only
#endif
typedef struct {uint32_t magic,seq,cmd,arg;float x[4];} Packet;
_Static_assert(sizeof(Packet)==32,"uart");
static uint16_t crc(const uint8_t *p){
    uint16_t c=65535;
    for(int i=0;i<32;i++){
        c^=(uint16_t)p[i]<<8;
        for(int j=0;j<8;j++)c=(c&32768)?(c<<1)^0x1021:c<<1;
    }
    return c;
}
static int phase=-1,pos,loading=-1;
static Policy saved;
static int handle(const Packet *in,Packet *out){
    uint32_t arg=in->arg;
    int rc;
    switch(in->cmd){
    case '?':{
        esp_chip_info_t chip;
        esp_chip_info(&chip);out->arg=chip.revision;out->x[0]=esp_clk_cpu_freq()/1000000;
        out->x[1]=sizeof policy;out->x[2]=BAL;out->x[3]=SWING;return 0;
    }
    case 'R':
        init_agent(arg);
        phase=loading=-1;return validate();
    case 'B':
        if(arg>1)return -3;
        phase=arg;pos=0;break;
    case 'T':
        if(phase<0||arg!=pos||pos>=(phase?SWING:BAL))return -5;
        rc=record(phase,pos,in->x);
        if(rc)return rc;
        pos++;
        if(pos==(phase?SWING:BAL)){out->arg=0xffffffffu;return 0;}
        break;
    case 'U':{
        if(phase<0||pos!=(phase?SWING:BAL)||arg<1||arg>10)return -5;
        int64_t now=esp_timer_get_time();
        for(int j=0;j<(int)arg;j++){
            rc=improve(phase,&out->x[0]);
            if(rc)return rc;
        }
        out->x[1]=(float)(esp_timer_get_time()-now);out->arg=policy.updates[phase];
        return 0;
    }
    case 'A':
        for(int j=0;j<4;j++)if(!isfinite(in->x[j]))return -4;
        return control(in->x,&out->x[0]);
    case 'P':
        if(arg>=sizeof policy/16)return -3;
        memcpy(out->x,(const uint8_t*)&policy+16*arg,16);return 0;
    case 'L':
        if(arg==0)loading=0;
        if(arg>=sizeof policy/16||arg!=loading)return -5;
        memcpy((uint8_t*)&saved+16*arg,in->x,16);
        if(++loading==sizeof policy/16){
            Policy old=policy;policy=saved;
            loading=phase=-1;
            rc=validate();if(rc)policy=old;
            return rc;
        }
        return 0;
    default:return -2;
    }
    float u;
    rc=sample(phase,pos,out->x,&u);
    if(!rc)memcpy(&out->arg,&u,4);
    return rc;
}
void app_main(void){
    init_agent(1);
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0,2048,0,0,NULL,0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0,921600));
    ESP_ERROR_CHECK(uart_set_rx_timeout(UART_NUM_0,2));
    for(;;){
        uint8_t wire[34];
        int n=uart_read_bytes(UART_NUM_0,wire,sizeof wire,portMAX_DELAY);
        if(n!=sizeof wire)continue;
        Packet in,out={0};
        memcpy(&in,wire,32);
        if(in.magic!=0x3743414c||crc(wire)!=(wire[32]+256*wire[33]))continue;
        out.magic=in.magic;out.seq=in.seq;
        out.cmd=handle(&in,&out);
        memcpy(wire,&out,32);
        uint16_t c=crc(wire);wire[32]=c;wire[33]=c>>8;
        uart_write_bytes(UART_NUM_0,wire,sizeof wire);
    }
}
