#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "lnn.h"
#include "cfc.h"
int main(void) {
    enum { N = LNN_ONLINE_FLOATS(LIQUID_WORK, LIQUID_H, LIQUID_O) };
    float a[N], x[]={.12f,.35f,.76f}, y[2], t[]={.3f,-.2f}, loss=0, first=0;
    #define MODEL weights,sizeof weights,a,N
    assert(lnn_online_init(weights,sizeof weights,a,N-1)==LNN_SIZE);
    assert(!lnn_online_init(MODEL));
    assert(lnn_learn(MODEL,t,2,.08f,&loss)==LNN_STATE);
    for (int i=0;i<50;i++) {
        assert(!lnn_reset(a,LIQUID_WORK+1));
        assert(!lnn_online_step(MODEL,x,3,.01f,y,2));
        assert(lnn_learn(MODEL,t,2,.08f,a)==LNN_BUFFER);
        assert(lnn_learn(MODEL,a,2,.08f,&loss)==LNN_BUFFER);
        assert(lnn_learn(MODEL,t,2,.08f,t)==LNN_BUFFER);
        assert(lnn_learn(MODEL,t,2,NAN,&loss)==LNN_NUMERIC);
        assert(!lnn_learn(MODEL,t,2,.08f,&loss));
        if (!i) first=loss;
        assert(lnn_learn(MODEL,t,2,.08f,&loss)==LNN_STATE);
    }
    assert(loss < first*.001f);
    printf("C loss %.9g -> %.9g\n",first,loss);
    return 0;
}
