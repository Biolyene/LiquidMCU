import {experiment} from "./web/ac_session.mjs";
import {createInterface} from "node:readline";
const lines=createInterface({input:process.stdin,terminal:false});
const it=lines[Symbol.asyncIterator]();
async function call(m){
  console.log(JSON.stringify(m));
  const r=await it.next();
  if(r.done)throw Error("Missing P4 reply");
  return JSON.parse(r.value);
}
try {
  const report=await experiment(call,Number(process.argv[2]));
  console.log(JSON.stringify({kind:"result",report}));
}finally{lines.close()}
