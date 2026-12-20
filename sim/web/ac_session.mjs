import {environment} from "./ac_env.mjs";

// Same local environment schedule for Node and the live browser.
// The board receives only reset/begin commands, a step index and four measurements.
export async function experiment(call,seed,notify=()=>{}){
  const env=await environment();
  const board=await call({kind:"reset",seed});
  const snapshots=[],tests=[],training=[];
  const read=()=>call({kind:"snapshot"});
  const initial=await read();
  const slots=[0,10,20,30,40];
  let samples=0;
  async function episode(id,k){
    const train=id<0;
    const name=train?"train":env.cases[id].name;
    let q=env.reset(id),sum=0,peak=0,sq=0,tail=0;
    await call({kind:"begin",train});
    for(let n=0;n<=200;n++){
      const x=q.map(v=>Math.round(v*1e6));
      const a=await call({kind:"obs",n,x,name,k});
      if(train&&n>0)samples++;
      if(!Number.isFinite(a.force)||Math.abs(a.force)>15||a.updates!==Math.floor(samples/96))throw Error("Unexpected action or counter");
      if(!train && k===0 && a.force!==0)throw Error("Expected zero initial policy");
      if(n>0){
        sum+=a.reward; peak=Math.max(peak,Math.abs(q[0]));
        sq+=q[2]**2;
        if(n>160)tail+=Math.abs(q[0]);
      }
      notify({kind:"frame",a,q,n,k,name,samples,sum});
      if(a.end){
        if(train&&n!==4)throw Error("Incomplete fragment");
        return {name,k,steps:n,seconds:n*.05,success:n===200&&Math.abs(q[0])<.85&&Math.abs(q[2])<.35,
          return:sum,peakX:peak,rmsDeg:Math.sqrt(sq/n)*180/Math.PI,tailMeters:n===200?tail/40:null};
      }
      q=env.advance(a.force,n);
    }
    throw Error("Missing terminal observation");
  }
  for(let k=0;k<=40;k++){
    if(slots.includes(k)){
      const before=await read();
      const changed=before.map((w,i)=>Number(initial[i]!==w));
      const count=(i,j)=>changed.slice(i,j).reduce((x,y)=>x+y,0);
      const layerChanges=[count(0,128),count(128,132),count(132,147)];
      if(k && layerChanges.includes(0))throw Error("No change in learner");
      for(const id of k===0||k===40?[0,1,2]:[1]){
        const score=await episode(id,k);
        tests.push(score);
        notify({kind:"score",score,layerChanges});
      }
      const after=await read();
      if(before.some((w,i)=>w!==after[i]))throw Error("Evaluation changed weights");
      snapshots.push({k,layerChanges,before,after});
    }
    if(k===40)break;
    let total=0;
    for(let i=0;i<24;i++)total+=(await episode(-1,k)).return;
    training.push({update:k+1,meanReward:total/96});
  }
  if(samples!==3840)throw Error("Incomplete training");
  return {seed,board,mujoco:env.version,samples,training,tests,snapshots};
}
