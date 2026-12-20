import {experiment} from "./ac_session.mjs";
const $=id=>document.getElementById(id);
const names={nominal:"无外力",load:"正向扰动",mirror:"反向扰动"};
let episodes={},timer,board,pending;
const ws=new WebSocket("ws://"+location.host+"/link/plant");
function fail(msg){
  $("hint").textContent=msg;
  $("status").textContent="连接中断";
  $("start").disabled=true;
  if(pending){clearTimeout(pending.deadline);pending.reject(Error(msg));pending=null;}
}
ws.onclose=e=>fail(e.code===4001?"串口已被实验页占用，请只保留一个窗口。":"请检查串口和 AC 固件，重新加载页面。");
ws.onmessage=e=>{
  const data=JSON.parse(e.data);
  if(!board){
    board=data;
    $("status").className="ok";
    $("status").textContent="实体 P4 · "+board.port+" · "+board.hz/1e6+" MHz";
    $("start").disabled=false;
  }else if(pending){
    clearTimeout(pending.deadline);pending.resolve(data);pending=null;
  }
};
function call(msg){
  return new Promise((resolve,reject)=>{
    const deadline=setTimeout(()=>{fail("等待板端响应超时");ws.close();},4000);
    pending={resolve,reject,deadline};
    ws.send(JSON.stringify(msg));
  });
}
function init(){
  clearTimeout(timer);episodes={};
  $("which").replaceChildren();$("which").disabled=$("replay").disabled=true;
  $("scores").innerHTML=[0,10,20,30,40].map(k=>'<div class="row">'+(k?k+" 次":"初始")+
    '<div class="track"><i id="bar'+k+'"></i></div><code id="s'+k+'">—</code></div>').join("");
  $("results").innerHTML=Object.entries(names).map(([n,title])=>'<tr><td>'+title+
    '</td><td id="before'+n+'">—</td><td id="after'+n+'">—</td><td id="deg'+n+'">—</td><td id="pos'+n+'">—</td></tr>').join("");
  $("impulse").setAttribute("visibility","hidden");
  $("verify").textContent="复测时冻结 Actor 和 Critic，逐位核对参数。";
  $("progress").style.width="0%";$("cost").textContent="—";
}
function draw({q,n,name,a,sum,k},replay=false){
  $("cart").setAttribute("transform","translate("+(350+q[0]*320)+",225)");
  $("arm").setAttribute("transform","rotate("+q[2]*180/Math.PI+")");
  $("impulse").setAttribute("visibility",["mirror","load"].includes(name)&&n>=80&&n<82?"visible":"hidden");
  $("impulse").setAttribute("transform",name==="mirror"?"scale(-1 1)":"scale(1 1)");
  $("time").textContent=(n*.05).toFixed(2)+" s";
  $("force").textContent=a.end?"回合结束":"推力 "+a.force.toFixed(3)+" N";
  $("panel").textContent=(replay?"回放 · ":"")+(name==="train"?"P4 探索 · 短片段":names[name]+" · "+k+" 次更新");
  $("reward").textContent=sum.toFixed(3);
}
function notify(m){
  if(m.kind==="frame"){
    const {a,samples,k,n,name}=m;
    if(name!=="train")(episodes[name+k]??=[]).push(m);
    if(a.updated)$("cost").textContent=(a.us/1000).toFixed(3)+" ms";
    if(name==="train" && samples%24!==0 && !a.updated)return;
    $("samples").textContent=samples+" / 3840";
    $("updates").textContent=a.updates+" / 40";
    $("progress").style.width=(100*samples/3840)+"%";
    $("hint").textContent=name==="train"?"训练中 · 每 24 个短片段更新一次。画面抽样显示，P4 每步都参与。":"冻结复测中 · 已关闭探索，不更新参数。";
    draw(m);
  }else{
    const {name,k,seconds,rmsDeg,tailMeters}=m.score;
    const duration=seconds.toFixed(2)+" s";
    if(name==="load"){
      $("bar"+k).style.width=seconds*10+"%";$("s"+k).textContent=duration;
    }
    if(k===0)$("before"+name).textContent=duration;
    if(k===40){
      $("after"+name).textContent=duration;$("deg"+name).textContent=rmsDeg.toFixed(3)+"°";
      $("pos"+name).textContent=tailMeters===null?"—":(100*tailMeters).toFixed(3)+" cm";
    }
    $("which").add(new Option(names[name]+" · "+k+" 次更新",name+k));
  }
}
$("start").onclick=async()=>{
  init();$("start").disabled=$("seed").disabled=true;
  try{
    const report=await experiment(call,Number($("seed").value),notify);
    const [c,o,v]=report.snapshots.at(-1).layerChanges;
    $("verify").textContent="Actor 改变 "+(c+o)+"/132，Critic 改变 "+v+"/15。全部复测前后参数一致。";
    $("hint").textContent="实板训练完成。选择回合回放，或更换种子从零开始。";
    $("start").textContent="重新训练";$("which").value="load40";
    $("start").disabled=$("seed").disabled=$("which").disabled=$("replay").disabled=false;
  }catch(e){fail(e.message);ws.close();}
};
$("replay").onclick=()=>{
  clearTimeout(timer);
  const frames=episodes[$("which").value];
  let i=0;
  function next(){draw(frames[i++],true);if(i<frames.length)timer=setTimeout(next,50);}
  next();
};
init();
