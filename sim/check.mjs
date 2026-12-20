// Runs the browser's WASM engines and actual P4 binary, with no JS optimizer.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {physics} from "./web/physics.mjs";
import {board} from "./web/board.mjs";
const load=name=>new Uint8Array(readFileSync(new URL("./web/"+name,import.meta.url)));
const plant=await physics(), frame=await board(load("p4.bin"), load("engine/esp_emu_bg.wasm"));
console.log("MuJoCo",plant.version,"ESP-EMU ESP32-P4 • 100 Hz simulated, SI units");
import {frames,loadN,labelFor,kickFor,Score} from "./web/experiment.mjs";
function run(mode) {
  const score=new Score();
  let q=plant.reset(), first, last;
  for(let n=0;n<frames;n++){
    const a=frame(n,q,mode,labelFor(mode));
    if(!n)first=a;
    assert.equal(a.updates,mode===1?n+1:mode===2?1000:0);
    if(mode!==1){assert.equal(a.bias,first.bias);assert.equal(a.loss,0)}
    assert.ok(Math.abs(a.force)<=15 && Math.abs(a.delta)<=1.5);
    // Train on a constant load. Reserve the impulse for the two evaluation runs.
    q=plant.step(a.force,loadN+kickFor(mode,n));
    score.sample(mode,n,a,q);
    last=a;
  }
  const result={mode,updates:last.updates,bias:last.bias,firstDelta:first.delta,
    lastLoss:last.loss,...score.result()};
  console.log(JSON.stringify(result));
  return result;
}
const base=run(0),train=run(1),test=run(2);
assert.equal(base.firstDelta,train.firstDelta);
assert.notEqual(base.bias,train.bias);
assert.equal(test.bias,train.bias);
assert.notEqual(test.firstDelta,base.firstDelta);
assert.ok(test.rmseN<base.rmseN && test.meanAbsCartLast2s<base.meanAbsCartLast2s);
const reset=frame(0,plant.reset(),0);
assert.equal(reset.updates,0);
assert.equal(reset.bias,base.bias);
assert.equal(reset.delta,base.firstDelta);
console.log("PASS: 3000 closed-loop frames; 1000 P4 updates; frozen replay and restart.");
