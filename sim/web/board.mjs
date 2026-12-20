import init,{WasmEmulator} from "./engine/esp_emu.mjs";
export async function board(firmware, wasm) {
  await init(wasm ? {module_or_path:wasm} : undefined);
  const cpu=new WasmEmulator("esp32p4");
  cpu.load_default_rom();
  cpu.load_firmware(firmware);
  const encoder=new TextEncoder();
  function receive(pattern,limit) {
    let output="";
    for(let i=0;i<limit;i++){
      output+=cpu.run_batch(40000);
      if(cpu.faulted() || output.includes("ERR ")) break;
      const match=output.match(pattern);
      if(match) return match;
    }
    throw Error("P4 UART 响应异常 "+output.slice(-120));
  }
  receive(/P4 SGD READY\r?\n/,500);
  return function frame(n,state,mode,label=0){
    if(state.length!==4 || state.some(x=>!Number.isFinite(x)||Math.abs(x)>1000)) throw Error("无效的状态");
    if(![0,1,2].includes(mode)||!Number.isFinite(label)||Math.abs(label)>1||(mode!==1&&label!==0))
      throw Error("错误的训练输入");
    const tx=["S",n,...state.map(x=>Math.round(x*10000)),mode,Math.round(label*10000)].join(" ");
    cpu.uart_input(encoder.encode(tx+"\n"));
    const rx=receive(/A (\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (\d+) (-?\d+) (\d+)\r?\n/,80);
    if(+rx[1]!==n) throw Error("UART 帧号不匹配");
    const [force,delta,y0,y1]=rx.slice(2,6).map(x=>Number(x)/10000);
    return {force,delta,y0,y1,updates:+rx[6],bias:rx[7]/1e6,loss:rx[8]/1e6,tx,rx:rx[0].trim()};
  };
}
