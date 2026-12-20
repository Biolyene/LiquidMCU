import {frames,loadN,kickFor,labelFor,Score} from "./experiment.mjs";
let hardware=null;
let mode=0,score=new Score();
const $=id=>document.getElementById(id);
const p4=location.pathname==="/p4", role=p4?"p4":"plant";
let plant,controller,ws,paired=false,epoch=0,run=0,n=0,playing=false,kick=0;
let pending=false,timeout,timer,q=[0,0,.12,0],last={},history=[],lines=[];
const labels=p4?["SGD 更新","首个偏置","训练损失","反馈力","CfC 修正","控制合力"]:
  ["摆杆角度","小车位置","控制合力","CfC 修正","SGD 更新","首个偏置"];
const units=p4?["","","","N","N","N"]:["°","m","N","N","",""];
const degrees=r=>r*180/Math.PI;
function status(text,ok=false){$("status").textContent=text;$("status").className=ok?"ok":""}
function hint(text){$("hint").textContent=text}
if(p4){
  $("compare").hidden=true;
  document.title="LiquidMCU · P4 控制端";
  $("title").textContent="ESP32-P4 控制端";
  $("tag").textContent="LIQUIDMCU 0.3  /  ESP-EMU";
  $("other").href="/"; $("other").textContent="打开物理端 ↗";
  $("panel").textContent="ESP-EMU · 虚拟串口";
  $("scene").setAttribute("hidden","");
  $("controls").hidden=true;
  $("terminal").hidden=$("meta").hidden=false;
  $("chartTitle").textContent="CfC 修正力";
}
$("metrics").innerHTML=labels.map((label,i)=>'<div class="row">'+label+'<span class="value"><span id="v'+i+'"></span> <small>'+units[i]+'</small></span></div>').join("");
const windowSize=()=>hardware?.window ? parseInt($("method").value,10) : 1;
function setTraining(){
  const size=windowSize();
  const text=size===1000?"整段更新 1 次":size===1?"每帧更新":"每 8 帧更新";
  $("stage1").querySelector("span").textContent="有标签 · "+text;
  $("changes").textContent="预计更新 "+(frames/size)+" 次";
}
$("method").onchange=setTraining;
function render(){
  const {force=0,delta=0,bias=0,loss=0,updates=0}=last;
  for(let i=0;i<3;i++)$("stage"+i).className=i===mode?"active":"";
  $("phase").textContent=kick?"瞬时推力 +4 N":"恒定外力 +0.4 N";
  const values=p4?[updates,bias,loss,force-delta,delta,force]:[degrees(q[2]),q[0],force,delta,updates,bias];
  values.forEach((v,i)=>$("v"+i).textContent=(!n && (p4||i>=4)) || (p4&&i===2&&mode!==1) ? "—" :
    i===(p4?0:4)?String(v):v.toFixed((p4&&i<3)||i===5&&!p4?6:4));
  if(hardware && last.infer_us!=null){
    $("ti").textContent=last.infer_us.toFixed(2)+" μs";
    $("tr").textContent=last.rtt_ms.toFixed(2)+" ms";
    if(last.sgd_us>0){
      $("tl").textContent=last.sgd_us.toFixed(2)+" μs";
      $("te").textContent=last.loss===0?"< 0.000001":last.loss.toFixed(6);
    }
  }
  $("frame").textContent="#"+String(n).padStart(5,"0");
  $("time").textContent=(n*.01).toFixed(2)+" s";
  $("cart").setAttribute("transform","translate("+(350+q[0]*320)+",225)");
  $("arm").setAttribute("transform","rotate("+degrees(q[2])+")");
  $("impulse").setAttribute("visibility",kick>0?"visible":"hidden");
  $("log").textContent=lines.join("\n");
  const span=Math.max(p4?.02:1,...history.map(Math.abs));
  $("trace").setAttribute("points",history.map((v,i)=>((500-history.length+i)*1.92).toFixed(1)+","+(52-47*v/span).toFixed(1)).join(" "));
}
function record(value){history.push(value);if(history.length>500)history.shift()}
function pause(){
  playing=false;clearTimeout(timer);
  $("play").textContent=n?"继续实验":"开始实验";
}
function reset(){
  $("method").disabled=false;
  if(hardware?.window)setTraining();
  pause();clearTimeout(timeout);pending=false;run++;n=0;kick=0;last={};history=[];
  mode=0;score=new Score();
  for(const id of ["ti","tl","tr","te"])$(id).textContent="—";
  for(const i of [0,2])for(const k of ["r","p","a"])$(k+i).textContent="—";
  if(plant)q=plant.reset();
  $("play").textContent="开始实验";$("play").disabled=!paired;
  lines=["P4 SGD READY"];render();
}
function transmit(type,payload){
  if(ws.readyState===1)ws.send(JSON.stringify({type,epoch,...payload}));
}
function request(){
  if(!playing||!paired||pending)return;
  pending=true;
  $("method").disabled=true;
  transmit("sensor",{n,run,q,mode,training:$("method").value,label:labelFor(mode)});
  timeout=setTimeout(()=>{pause();pending=false;run++;$("play").disabled=true;hint("等待超时。请检查控制端，复位后再试。")},4000);
}
$("play").onclick=()=>{
  if(playing){pause();hint("已暂停。继续时保留 CfC 隐状态。");return}
  playing=true;$("play").textContent="暂停";
  hint("各阶段 10 秒仿真时间。原始和复测阶段均在第 4 秒施加 4 N 推力，持续 80 ms。");request();
};
$("reset").onclick=()=>{reset();if(paired)hint("已复位。下一帧从固件初始权重开始。")};

function receive(msg){
  if(msg.type==="link"){
    paired=msg.paired;epoch=msg.epoch;reset();
    status(paired?"双端已连接":p4?"等待物理端":"等待 P4 控制端",paired);
    if(msg.hardware){
      hardware=msg.hardware;
      $("telemetry").hidden=false;
      $("tag").textContent="LIQUIDMCU   /   HARDWARE IN THE LOOP";
      $("title").textContent="倒立摆 · 实板在线校准";
      if(hardware.window){
        document.title="LiquidMCU · P4 全网反传";
        $("title").textContent="倒立摆 · CfC 反向传播";
        $("training").hidden=false;
        setTraining();
      }
      $("other").hidden=true;
      $("panel").textContent="MuJoCo "+plant.version+"   ×   ESP32-P4 Rev "+Math.floor(hardware.revision/100)+"."+(hardware.revision%100);
      status("实体 P4 · "+hardware.port+" · "+hardware.hz/1e6+" MHz",true);
    }
    hint(!paired?"请在另一窗口打开右上角的链接。":p4?"等待物理端发送状态，首帧会重置网络。":"点击开始实验，自动执行基线、训练和冻结复测。");
    return;
  }
  if(!paired||epoch!==msg.epoch)return;
  if(p4&&msg.type==="sensor"){
    if(msg.n===0){history=[];lines=[];hint("S 为输入，A 为固件回包。偏置和损失以百万分之一为单位。")}
    n=msg.n+1;q=msg.q;mode=msg.mode;
    last=controller(msg.n,q,mode,msg.label);
    lines.push("→ "+last.tx,"← "+last.rx);lines=lines.slice(-10);
    transmit("action",{run:msg.run,n:msg.n,force:last.force,delta:last.delta,bias:last.bias,updates:last.updates,loss:last.loss});
    record(last.delta);render();
  }else if(!p4&&msg.type==="action"&&pending&&msg.run===run&&msg.n===n){
    clearTimeout(timeout);pending=false;
    if(!Number.isFinite(msg.force)||Math.abs(msg.force)>15||!Number.isFinite(msg.delta))throw Error("控制力无效");
    last=msg;kick=kickFor(mode,n);
    q=plant.step(msg.force,loadN+kick);
    score.sample(mode,n,msg,q,windowSize());
    if(msg.changed && mode>0){
      const a=msg.changed;
      $("changes").textContent="已改变 "+a.reduce((v,x)=>v+x,0)+" / 578 个参数";
      $("changes").title="前置层、候选 A、候选 B、时间斜率、门偏移、输出层分别改变 "+a.join("、");
    }
    n++;record(degrees(q[2]));render();
    if(n===frames){
      if(mode!==1){
        const r=score.result();
        $("r"+mode).textContent=r.rmseN.toFixed(4)+" N";
        $("p"+mode).textContent=(100*r.meanAbsCartLast2s).toFixed(3)+" cm";
        $("a"+mode).textContent=r.angleRmsDeg.toFixed(4)+"°";
      }
      if(mode===2){
        pause();$("play").disabled=true;$("play").textContent="已完成";
        hint("复测已完成。复位可重新运行全部三个阶段。");return;
      }
      mode++;n=0;q=plant.reset();score=new Score();history=[];
    }
    if(playing)timer=setTimeout(request,5);
  }
}
function fail(e){
  pause();clearTimeout(timeout);$("play").disabled=true;paired=false;
  status("已停止");hint(e.message);if(ws){ws.onclose=null;ws.close()}
}
async function boot(){
  if(p4){
    const {board}=await import("./board.mjs");
    controller=await board(new Uint8Array(await (await fetch("/p4.bin")).arrayBuffer()));
  }else{
    const {physics}=await import("./physics.mjs");plant=await physics();
    $("panel").textContent="MuJoCo "+plant.version+" · 物理端";
  }
  reset();
  ws=new WebSocket("ws://"+location.host+"/link/"+role);
  ws.onmessage=e=>{try{receive(JSON.parse(e.data))}catch(err){fail(err)}};
  ws.onclose=e=>fail(Error(e.code===4010?"实板未响应，请检查连接、串口占用和 RAM 固件。":e.code===4001?"该端已有窗口，请使用已打开的页面。":"连接中断，请检查本机服务并刷新页面。"));
}
boot().catch(fail);
