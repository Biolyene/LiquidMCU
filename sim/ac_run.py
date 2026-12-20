"""Run real P4 + MuJoCo in lockstep, with all learning inside the board."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from ac_link import ACBoard

ROOT=Path(__file__).resolve().parent

def run(board,seed,out):
    out.mkdir(parents=True,exist_ok=False)
    proc=subprocess.Popen(["node","ac_hil.mjs",str(seed)],cwd=ROOT,text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf-8")
    rows=[]
    start=time.perf_counter()
    report=None
    try:
        with (out/"frames.csv").open("w",newline="",encoding="utf8") as f:
            for line in proc.stdout:
                m=json.loads(line)
                if m["kind"]=="result":
                    report=m["report"]
                    break
                a=board.handle(m)
                if m["kind"]=="obs":
                    row=dict(test=m["name"],batch=m["k"],frame=m["n"],**a)
                    if not rows:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    rows.append(row)
                    writer.writerow(row)
                    if a["updated"] and a["updates"]%10==0:
                        print("seed",seed,"update",a["updates"],"board us",a["us"],flush=True)
                proc.stdin.write(json.dumps(a)+"\n")
                proc.stdin.flush()
        proc.stdin.close()
        if proc.wait(timeout=5) or not report or report["samples"]!=3840:
            raise RuntimeError("Incomplete run")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    report["wallSeconds"]=time.perf_counter()-start
    report["observations"]=len(rows)
    report["trace_sha256"]=hashlib.sha256((out/"frames.csv").read_bytes()).hexdigest()
    def timing(v):
        return dict(n=len(v),median=statistics.median(v),maximum=max(v))
    report["update_us"]=timing([r["us"] for r in rows if r["updated"]])
    report["eval_action_us"]=timing([r["us"] for r in rows if r["test"]!="train" and not r["end"]])
    report["uart_ms"]=timing([r["rtt_ms"] for r in rows])
    (out/"report.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    print("COMPLETE",seed,report["tests"][-2],flush=True)

if __name__=="__main__":
    board=ACBoard(sys.argv[1])
    try:
        for seed in map(int,sys.argv[3:] or [17,29,43]):
            run(board,seed,Path(sys.argv[2])/f"ac-{seed}")
    finally:
        board.close()
