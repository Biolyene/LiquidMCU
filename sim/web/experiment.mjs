// Same schedule for the two-browser demo and the headless regression.
export const frames=1000, loadN=0.4;
export const labelFor=mode=>mode===1 ? loadN : 0;
export const kickFor=(mode,n)=>mode!==1 && n>=400 && n<408 ? 4 : 0;

export class Score {
  sum=0; tail=0; angle=0; peak=0;
  sample(mode,n,a,q,windowSize=1){
    if (a.updates !== Math.floor([0,n+1,frames][mode]/windowSize)) throw Error("P4 更新计数不一致");
    if (!Number.isFinite(a.delta)||Math.abs(a.delta)>1.5 || !Number.isFinite(a.force)||Math.abs(a.force)>15)
      throw Error("固件返回越界输出");
    if(q.some(x=>!Number.isFinite(x)) || Math.abs(q[2])>.7 || Math.abs(q[0])>.88)
      throw Error("超出倒立摆实验范围");
    this.sum+=(a.delta+loadN)**2;
    this.angle+=q[2]**2;
    this.peak=Math.max(this.peak,Math.abs(q[2]));
    if(n>=frames-200)this.tail+=Math.abs(q[0]);
  }
  result(){
    return {rmseN:Math.sqrt(this.sum/frames),meanAbsCartLast2s:this.tail/200,
      angleRmsDeg:Math.sqrt(this.angle/frames)*180/Math.PI,peakRad:this.peak};
  }
}
