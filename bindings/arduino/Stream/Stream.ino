#include <LiquidMCU.h>
#include "cfc.h"

LiquidCfC<LIQUID_I, LIQUID_H, LIQUID_O, LIQUID_WORK> model(weights);
unsigned long previous;
void setup() {
    Serial.begin(115200);
    previous = micros();
}
void loop() {
    unsigned long now = micros();
    unsigned long delta = now - previous;
    if (delta < 10000UL) return;
    previous = now;
    float x[] = {0.12f, 0.35f, 0.76f};
    float y[2];
    if (!model.step(x, delta * 1e-6f, y)) {
        Serial.print(y[0], 6);
        Serial.print(',');
        Serial.println(y[1], 6);
    }
}
