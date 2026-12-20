import {environment} from "./web/ac_env.mjs";
import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
const a=spawn(process.argv[2],[],{stdio:["pipe","pipe","inherit"]});
const lines=createInterface({input:a.stdout,terminal:false})[Symbol.asyncIterator]();
async function send(s){
 a.stdin.write(s+"\n");
 const line=await lines.next();
 if(line.done) throw Error("host trainer stopped");
 return line.value;
}
try{
 for (const seed of process.argv.slice(3)){
 const e=await environment();
 await send("R "+seed);
 async function run(id){
    await send("B "+Number(id<0));
    let q=e.reset(id),sum=0;
    for(let n=0;n<=200;n++){
       const [,seq,u,r,k,done]=(await send("O "+n+" "+q.map(x=>Math.round(x*1e6)).join(" "))).split(" ").map(Number);
       sum+=r/1e6;
       if(done)return [k,n,Math.round(sum),...q.map(x=>x.toFixed(3))].join(" ");
       q=e.advance(u/1e6,n);
    }
 }
 for(let k=0;k<=100;k++){
    if(k%10===0)console.log(seed,await run(0),await run(1));
    if(k<100)for(let z=0;z<24;z++)await run(-1);
 }
 }
}finally{a.stdin.end()}
