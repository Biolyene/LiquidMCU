#include "LiquidMCU.hpp"
#include "cfc.h"

extern "C" {
float results[2];
int test_entry() {
    LiquidCfC<LIQUID_I,LIQUID_H,LIQUID_O,LIQUID_WORK> model(weights);
    const float x[] = {0.12f, 0.35f, 0.76f};
    return model.step(x, 0.01f, results);
}
}

#ifndef LIQUID_BARE
#include <cstdio>
int main() {
    int rc = test_entry();
    if (!rc) std::printf("%.9g %.9g\n", (double)results[0], (double)results[1]);
    return rc;
}
#endif
