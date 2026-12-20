"""Collect board timing and reproduce the three-phase experiment with MuJoCo WASM."""
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from p4_serial import Board

ROOT = Path(__file__).resolve().parent

def stats(values):
    s=sorted(values)
    return dict(count=len(s),median=statistics.median(s),p95=s[math.ceil(.95*len(s))-1],
                mean=statistics.mean(s),maximum=s[-1])

def experiment(board, out):
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    samples=[]
    print("Handshake",board.info,flush=True)
    window=board.info.get("window",1)
    method="bptt" if "window" in board.info else "original"
    checkpoints=[]
    proc=subprocess.Popen(["node",str(ROOT/"hil.mjs"),str(window),method],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,encoding="utf-8",cwd=ROOT)
    try:
        end={}
        start=None
        with (out/"frames.csv").open("w",newline="",encoding="utf-8") as fp:
            for line in proc.stdout:
                msg=json.loads(line)
                if "stage" in msg:
                    results.append(msg["stage"])
                    checkpoints.append(board.query())
                    print("Phase",msg["stage"],flush=True)
                    continue
                if "pass" in msg:
                    end=msg
                    break
                if start is None:
                    start=time.perf_counter()
                q=msg["q"]
                a=board.frame(msg["n"],q,msg["mode"],msg["label"])
                row=dict(mode=msg["mode"],frame=msg["n"],x=q[0],v=q[1],theta=q[2],omega=q[3],
                         load_N=.4,kick_N=msg["kick"],label=msg["label"],**a)
                if not samples:
                    writer=csv.DictWriter(fp,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                samples.append(row)
                proc.stdin.write(json.dumps(a)+"\n")
                proc.stdin.flush()
        seconds=time.perf_counter()-start if start else 0
        proc.stdin.close()
        if proc.wait(timeout=5) or not end.get("pass") or len(samples)!=3000 or len(results)!=3:
            raise RuntimeError("Incomplete experiment")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    final=board.query()
    if final["updates"]!=1000//window or final["uptime_ms"]<board.info["uptime_ms"]:
        raise RuntimeError("SGD state or board uptime changed unexpectedly")
    if method=="bptt":
        trained=checkpoints[1]["changed"]
        if any(checkpoints[0]["changed"]) or trained!=checkpoints[2]["changed"] or not trained[-1]:
            raise RuntimeError("unexpected frozen parameter counts")
        if (not all(trained) if board.info["full"] else any(trained[:-1])):
            raise RuntimeError("unexpected trainable layers")
    report=dict(checkpoints=checkpoints,board=board.info,final=final,mujoco=end["version"],seconds=seconds,
                frames=len(samples),stages=results,
                infer_us=stats([s["infer_us"] for s in samples]),
                sgd_us=stats([s["sgd_us"] for s in samples if s["sgd_us"]>0]),
                rtt_ms=stats([s["rtt_ms"] for s in samples]),
                over_10ms=sum(s["rtt_ms"]>10 for s in samples),
                trace_sha256=hashlib.sha256((out/"frames.csv").read_bytes()).hexdigest())
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("PASS",out)

if __name__=="__main__":
    port=sys.argv[1]
    out=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/"runs"/time.strftime("%Y%m%d-%H%M%S")
    board=Board(port)
    try:
        if len(sys.argv)>3:
            if len(sys.argv)!=5 or sys.argv[4] not in ("all","head"):
                raise SystemExit("hil.py PORT OUTPUT WINDOW all|head")
            board.configure(int(sys.argv[3]),sys.argv[4]=="all")
        experiment(board,out)
    finally:
        board.close()
