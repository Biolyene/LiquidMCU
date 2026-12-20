#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>

using namespace std;
using State = array<double,4>;
void require(bool ok, const string& why) { if (!ok) throw runtime_error(why); }

struct Serial {
    HANDLE fd=INVALID_HANDLE_VALUE;
    ~Serial(){if(fd!=INVALID_HANDLE_VALUE)CloseHandle(fd);}
    string send(const string& s) {
        string line=s+"\n",out;
        DWORD n=0;
        require(WriteFile(fd,line.data(),(DWORD)line.size(),&n,nullptr)&&n==line.size(),"UART write failed");
        for(;;){
            char buf[192];
            require(ReadFile(fd,buf,sizeof(buf),&n,nullptr)&&n,"No response from P4. Close serial monitors and reload the AC firmware.");
            for(DWORD i=0;i<n;i++){
                if(buf[i]=='\n')return out;
                if(buf[i]!='\r')out+=buf[i];
            }
            require(out.size()<192,"Invalid UART frame");
        }
    }
    void openPort(const string& port){
        require(port.rfind("COM",0)==0&&port.size()>3&&port.find_first_not_of("0123456789",3)==string::npos,"Invalid port");
        fd=CreateFileA(("\\\\.\\"+port).c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_EXISTING,0,nullptr);
        require(fd!=INVALID_HANDLE_VALUE,port+" busy or unavailable. Close the previous HIL page.");
        DCB config={};config.DCBlength=sizeof(config);
        require(GetCommState(fd,&config),"UART configuration failed");
        config.BaudRate=460800;config.ByteSize=8;config.Parity=NOPARITY;config.StopBits=ONESTOPBIT;
        config.fBinary=TRUE;config.fDtrControl=DTR_CONTROL_DISABLE;config.fRtsControl=RTS_CONTROL_DISABLE;
        config.fOutxCtsFlow=config.fOutxDsrFlow=config.fDsrSensitivity=config.fInX=config.fOutX=config.fParity=0;
        COMMTIMEOUTS t={MAXDWORD,MAXDWORD,850,0,850};
        require(SetCommState(fd,&config)&&SetCommTimeouts(fd,&t),"Cannot set UART rate");
        Sleep(120);PurgeComm(fd,PURGE_RXCLEAR);
        const string hello=send("?");
        printf("Handshake %s\n",hello.c_str());
        int rev,hz,arena;
        require(sscanf(hello.c_str(),"AC1 P4 %d %d %d",&rev,&hz,&arena)==3 && rev>=100 && rev<200 && hz>0 && arena==12532,
            "Expected the LiquidMCU AC firmware on P4 Rev 1.x.");
    }
    void ok(const string& cmd){require(send(cmd)=="OK","Command rejected: "+cmd);}
    vector<unsigned> params(){
        vector<unsigned> out;
        for(int n=0;n<147;n+=12){
            auto row=send("P "+to_string(n));
            string head="P "+to_string(n)+" ";
            require(row.find(head)==0,"Invalid parameter block");
            const char* s=row.c_str()+head.size();
            for(int j=n;j<min(n+12,147);j++){
                char* end=nullptr;unsigned v=strtoul(s,&end,16);
                require(end>s,"Incomplete parameter read");out.push_back(v);s=end;
            }
        }
        return out;
    }
};
struct Plant {
    mjModel* m=nullptr;
    mjData* d=nullptr;
    int pole=0,handle=0,updates=0,seq=0,ticks=0,fragments=0,cycles=0;
    bool train=false;
    double force=0;
    uint32_t rng=907;
    vector<unsigned> initial,frozen;
    Serial p4;
    ~Plant(){if(d)mj_deleteData(d);if(m)mj_deleteModel(m);}
    void init(const string& port){
        char err[1024]={};
        m=mj_loadXML("cart.xml",nullptr,err,sizeof(err));
        if(!m)throw runtime_error(err);
        d=mj_makeData(m);
        pole=mj_name2id(m,mjOBJ_BODY,"pole");handle=mj_name2id(m,mjOBJ_GEOM,"handle");
        require(d&&pole>0&&handle>0&&m->nq==2&&m->nv==2&&m->nu==1,"Wrong cart model");
        require(abs(m->body_mass[pole]-.1)<1e-10 && abs(m->body_mass[1]-1)<1e-10,"Model mass mismatch");
        wchar_t path[2048]={};
        GetModuleFileNameW(GetModuleHandleW(L"mujoco.dll"),path,2048);
        printf("MuJoCo %s : %ls\n",mj_versionString(),path);
        p4.openPort(port);
    }
    void reset(const State& x){
        mj_resetData(m,d);
        d->qpos[0]=x[0];d->qvel[0]=x[1];d->qpos[1]=x[2];d->qvel[1]=x[3];
        mj_forward(m,d);ticks=0;seq=0;force=0;
        p4.ok(train?"B 1":"B 0");
    }
    void observe(){
        // AC1 caps evaluation at 200 actions. Start a new hidden state only;
        // preserve physical position, velocity, and all frozen weights.
        if(!train&&seq==200){p4.ok("B 0");seq=0;}
        char tx[128];
        auto quant=[](double x){return (int)floor(x*1e6+.5);};
        snprintf(tx,sizeof(tx),"O %d %d %d %d %d",seq,quant(d->qpos[0]),quant(d->qvel[0]),quant(d->qpos[1]),quant(d->qvel[1]));
        auto s=p4.send(tx);
        int n,u,r,k,end;
        require(sscanf(s.c_str(),"A %d %d %d %d %d %d",&n,&u,&r,&k,&end,&cycles)==6 &&
            n==seq&&u>=-15000000&&u<=15000000&&k==(train?(fragments*4+n)/96:updates)&&
            end==(train&&n==4)&&cycles>0,"Unexpected P4 response: "+s);
        force=u/1e6;updates=k;seq++;
    }
    void step(double cart,double bob){
        d->ctrl[0]=force;
        d->qfrc_applied[0]=cart;d->qfrc_applied[1]=0;
        if(bob){
            const mjtNum f[3]={bob,0,0};
            mj_applyFT(m,d,f,nullptr,d->geom_xpos+3*handle,pole,d->qfrc_applied);
        }
        mj_step(m,d);ticks++;
    }
    double draw(){rng=rng*1664525u+1013904223u;return rng/2147483648.-1.;}
    void start(){
        train=true;updates=0;fragments=0;rng=907;
        p4.ok("R 17");initial=p4.params();
        require(initial[128]==0&&initial[129]==0&&initial[130]==0&&initial[131]==0,"Nonzero initial action");
    }
    void fragment(){
        reset({.13*draw(),.24*draw(),.036*draw(),.24*draw()});
        for(int i=0;i<4;i++){
            observe();
            for(int j=0;j<25;j++)step(0,0);
        }
        observe();fragments++;
        if(fragments%240==0)printf("Training %d/40 : %d transitions\n",updates,fragments*4);
        if(fragments==960){
            frozen=p4.params();
            int a=0,c=0;
            for(int i=0;i<147;i++)if(frozen[i]!=initial[i]) (i<132?a:c)++;
            require(a>4&&c>0&&updates==40,"No training progress");
            printf("Frozen: changed actor %d/132, critic %d/15\n",a,c);train=false;
        }
    }
    bool exceeded()const{return abs(d->qpos[0])>=.85||abs(d->qpos[1])>=.35;}
    void play(){reset({0,0,.12,0});}
    bool tick(double cart,double bob){
        if(exceeded())return false;
        if(ticks%25==0)observe();
        step(cart,bob);return !exceeded();
    }
    void verify(){
        for(int test=0;test<5;test++){
            play();
            double peak=0,angle=0;
            for(int i=0;i<5600;i++){
                bool pulse=i>=2000&&i<2050;
                double cart=pulse?(test==1?4.:test==2?-4.:0.):0.;
                double bob=pulse?(test==3?.32:test==4?-.32:0.):0.;
                require(tick(cart,bob),"Policy lost balance");
                if(i>=2000){
                    peak=max(peak,abs(d->qpos[0]));angle=max(angle,abs(d->qpos[1]));
                }
            }
            printf("trial %d peak after t=4: %.4f m %.3f deg; end %.5f m %.4f deg\n",test,peak,angle*57.29578,d->qpos[0],d->qpos[1]*57.29578);
            require(abs(d->qpos[0])<.015&&abs(d->qpos[1])<.01,"Did not recover");
        }
        require(p4.params()==frozen,"Weights changed in evaluation");
        puts("PASS: 5 trials / 11.2 s each, 147 frozen parameters");
    }
};
