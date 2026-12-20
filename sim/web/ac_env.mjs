import {physics} from "./physics.mjs";

// Exogenous resets use an independent PRNG. The board never receives the force disturbance.
export async function environment(seed=907){
  const p=await physics();
  function draw(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
  const cases=[
    {name:"nominal",theta:.12,load:0,kick:0},
    {name:"load",theta:.12,load:.4,kick:4},
    {name:"mirror",theta:-.12,load:-.4,kick:-4}
  ];
  let test;
  function reset(id){
    test=cases[id];
    return p.reset(test?[0,0,test.theta,0]:[.13*draw(),.24*draw(),.036*draw(),.24*draw()]);
  }
  function advance(u,t){
    let q;
    for(let i=0;i<5;i++){
      const n=t*5+i;
      q=p.step(u,test?test.load+(n>=400&&n<408?test.kick:0):0);
    }
    return q;
  }
  return {reset,advance,cases,version:p.version};
}
