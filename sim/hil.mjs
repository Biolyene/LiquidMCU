// MuJoCo provides observations and integrates actions. All inference and SGD run on the board.
import {physics} from "./web/physics.mjs";
import {frames,loadN,labelFor,kickFor,Score} from "./web/experiment.mjs";
import {createInterface} from "node:readline";
import assert from "node:assert/strict";

const plant=await physics();
const lines=createInterface({input:process.stdin, terminal:false});
const it=lines[Symbol.asyncIterator]();
const results=[];
try {
  for(const mode of [0,1,2]){
    const score=new Score();
    let q=plant.reset(),first,last;
    for(let n=0;n<frames;n++){
      const kick=kickFor(mode,n);
      console.log(JSON.stringify({mode,n,q,label:labelFor(mode),kick}));
      const a=JSON.parse((await it.next()).value);
      if(n===0) first=a;
      if(mode!==1){
        assert.equal(a.bias,first.bias);
        assert.equal(a.loss,0);
      }
      q=plant.step(a.force,loadN+kick);
      score.sample(mode,n,a,q,Number(process.argv[2] || 1));
      last=a;
    }
    const stage={mode,updates:last.updates,bias:last.bias,firstDelta:first.delta,...score.result()};
    results.push(stage);
    console.log(JSON.stringify({stage}));
  }
  const [base,trained,test]=results;
  assert.equal(base.firstDelta,trained.firstDelta);
  assert.notEqual(trained.bias,base.bias);
  assert.equal(test.bias,trained.bias);
  assert.notEqual(test.firstDelta,base.firstDelta);
  if(process.argv[3]!=="bptt") assert.ok(test.rmseN<base.rmseN && test.meanAbsCartLast2s<base.meanAbsCartLast2s);
  console.log(JSON.stringify({pass:true,version:plant.version}));
} finally {
  lines.close();
}
