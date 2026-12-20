#include "liquidmcu.h"
#include "cfc.h"
static float arena[LIQUID_WORK];
static liquid_model_t model;
float results[2];

int test_entry(void) {
    const float x[3] = {0.12f, 0.35f, 0.76f};
    int rc = liquid_init(&model, weights, sizeof weights, arena, LIQUID_WORK);
    if (rc) return rc;
    return liquid_step(&model, x, 3, 0.01f, results, 2);
}

#ifndef LIQUID_BARE
#include <stdio.h>
int main(void) {
    int rc = test_entry();
    if (!rc) printf("%.9g %.9g\n", (double)results[0], (double)results[1]);
    return rc;
}
#endif
