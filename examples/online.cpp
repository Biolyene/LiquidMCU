#include "LiquidMCU.hpp"
#include "cfc.h"
#include <cassert>
#include <cstdio>
int main() {
    LiquidOnline<LIQUID_I,LIQUID_H,LIQUID_O,LIQUID_WORK> net(weights);
    float x[]={.12f,.35f,.76f}, y[2], target[]={.3f,-.2f}, loss, first=0;
    if (net.status()) return 1;
    for (int i=0;i<50;++i) {
        if (net.reset() || net.step(x,.01f,y) || net.learn(target,.08f,loss)) return 2;
        if (!i) first=loss;
    }
    std::printf("C++ loss %.9g -> %.9g\n",first,loss);
    return loss < first*.001f ? 0 : 3;
}
