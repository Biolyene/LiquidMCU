// Application-specific curriculum. No pre-trained gains, action targets or host rewards.
#include "agent.h"
#include "lnn.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
_Static_assert(sizeof(Net)==608 && sizeof(Policy)==1344,"wire layout");
Policy policy;
static uint32_t rng;
// The application reserves one arena at startup. No per-update allocations.
static float (*rows)[11], *dts, *scratch, state[4];
static float start[4],base[4],random_action,action;
static const float scale[]={.08f,.35f,.22f,.45f};
static const float force_scale[]={15.f,24.f};
static const lnn_ac_config_t cfg={{LNN_READOUT,LNN_SGD,0,0},.00001f,1};
static float random_unit(void) {
    float zero=0,a=0;
    lnn_ac_explore(&rng,&zero,1,1,&a);
    return a;
}
void init_agent(uint32_t seed) {
    if(!rows){
        rows=calloc(SWING*12+8200,sizeof(float));
        if(!rows)abort();
        dts=(float*)(rows+SWING);scratch=dts+SWING;
    }
    rng=seed;
    memset(&policy,0,sizeof policy);
    memset(state,0,sizeof state);
    for(int p=0;p<2;p++){
        Net *m=&policy.net[p];
        memcpy(m->magic,"CFC1",4);
        m->i=m->h=4;m->o=1;
        // Small diagonal tanh encoder. Both candidate branches start alike.
        for(int j=0;j<4;j++)m->p[36*j+1+j]=m->p[36*j+10+j]=.02f;
    }
}
int validate(void){
    for(int p=0;p<2;p++){
        Net *m=&policy.net[p];
        if(memcmp(m->magic,"CFC1",4)||m->i!=4||m->h!=4||m->o!=1||m->b!=0)return -2;
        lnn_info_t info;
        if(lnn_info((const uint8_t*)m,sizeof *m,&info))return -2;
        for(int j=0;j<15;j++)if(!isfinite(policy.q[p][j]))return -4;
    }
    return 0;
}
// angle from upright, angular rate, rail position, rail velocity.
static float gap(const float *x){return 1-cosf(x[0])-x[1]*x[1]/29.43f;}
static float cost(const float *x){
    float e=gap(x),v=x[3]+2.6f*x[2];
    return e*e+.068f*v*v;
}
static void encode(int p,const float *x,float *z){
    if(!p){for(int j=0;j<4;j++)z[j]=x[j]/scale[j];return;}
    float j=x[1]*cosf(x[0]);
    // Break the left/right symmetry only at exact rest.
    if(fabsf(j)<1.e-6f)j=.02f;
    z[0]=tanhf(4*j)*tanhf(5*gap(x));
    z[1]=x[2];z[2]=x[3]*.5f;z[3]=1;
}
int sample(int p,int n,float *obs,float *force){
    if((unsigned)p>1||(unsigned)n>=(p?SWING:BAL))return -3;
    if(!p){
        if(!(n%2)){
            for(int j=0;j<4;j++)base[j]=scale[j]*random_unit();
            random_action=random_unit();
        }
        for(int j=0;j<4;j++)start[j]=n%2?-base[j]:base[j];
        action=n%2?-random_action:random_action;
    }else{
        // Stratified initial angles and velocities. Probe three actions from
        // each state. Random signs are paired to prevent a preferred direction.
        if(!(n%48)){
            int k=n/48;
            base[0]=(k/4+.5f+.3f*random_unit())*(3.14159265f/8);
            base[1]=(k%4+.5f+.3f*random_unit())*2;
            base[2]=.3f+.7f*fabsf(random_unit());
            base[3]=.6f+1.4f*fabsf(random_unit());
        }
        int sign=n/3;
        start[0]=(sign&8?1.f:-1.f)*base[0];start[1]=(sign&1)?base[1]:-base[1];
        start[2]=(sign&2)?base[2]:-base[2];start[3]=(sign&4)?base[3]:-base[3];
        action=(float)(n%3-1);
    }
    memcpy(obs,start,sizeof start);
    *force=force_scale[p]*action;
    return 0;
}
int record(int p,int n,const float *next){
    if((unsigned)p>1||(unsigned)n>=(p?SWING:BAL))return -3;
    for(int j=0;j<4;j++)if(!isfinite(next[j]))return -4;
    float *r=rows[n];
    encode(p,start,r);r[4]=action;
    if(!p){
        r[5]=-(r[0]*r[0]+.05f*r[1]*r[1]+.18f*r[2]*r[2]+.06f*r[3]*r[3]+.04f*action*action);
        r[6]=.994f;
    }else{
        r[5]=cost(start)-cost(next)-.022f*action*action;
        r[6]=0; // A short-horizon contextual bandit, no bootstrap.
    }
    encode(p,next,r+7);
    dts[n]=p?.03f:.04f;
    return 0;
}
int improve(int p,float *mse){
    if((unsigned)p>1)return -3;
    Net *m=&policy.net[p];int t=p?SWING:BAL;
    lnn_ac_size_t s;
    int rc=lnn_ac_size((uint8_t*)m,sizeof *m,t,cfg,&s);
    if(rc||s.row!=11||s.scratch>8200||s.critic!=15||s.persistent!=4)return -3;
    rc=lnn_ac_train((uint8_t*)m,sizeof *m,&rows[0][0],t*11,dts,t,cfg,.45f,
                    policy.q[p],15,state,4,scratch,s.scratch,mse);
    if(!rc)policy.updates[p]++;
    return rc;
}
int control(const float *x,float *force){
    // Capture region only selects the trained head. No additive stabilizer.
    int p=!(fabsf(x[0])<.65f && fabsf(x[1]+3.83f*x[0])<2.6f && fabsf(x[2]+.24f*x[3])<1.5f);
    float w[9]={0},z[4],u;
    encode(p,x,z);
    int rc=lnn_step((const uint8_t*)&policy.net[p],sizeof(Net),w,9,z,4,.01f,&u,1);
    if(rc)return rc;
    *force=fmaxf(-95,fminf(95,force_scale[p]*u));
    return 0;
}
