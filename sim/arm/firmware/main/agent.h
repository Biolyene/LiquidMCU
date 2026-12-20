#pragma once
#include <stdint.h>
enum { BAL=256, SWING=1536, NPARAM=149 };
typedef struct { uint8_t magic[4]; uint16_t i,h,o,b; float p[NPARAM]; } Net;
typedef struct { Net net[2]; float q[2][15]; uint32_t updates[2]; } Policy;
extern Policy policy;
void init_agent(uint32_t seed);
int sample(int phase,int n,float *obs,float *force);
int record(int phase,int n,const float *next);
int improve(int phase,float *mse);
int control(const float *obs,float *force);
int validate(void);
