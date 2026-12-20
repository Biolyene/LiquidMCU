"""Physical P4 chooses all training states/actions and computes all rewards and updates."""
import argparse
import csv
import hashlib
import json
import math
import struct
import time
from plant import Arm, lib, wrap, ROOT

def digest(data):
    return hashlib.sha256(data).hexdigest()

def rollout(a, path, baseline=False, drop_at=2100):
    lib.reset(-math.pi,0,0,0)
    a.board.count=0
    a.read()
    rows=[]
    with path.open("w",newline="") as out:
        w=csv.writer(out)
        w.writerow(("seconds","angle_rad","omega","rail_m","velocity","newtons","push","external_torque","hold","stable"))
        for n in range(300 if baseline else drop_at+1300):
            hold=drop_at<=n<drop_at+340
            push=12 if 900<=n<918 else 0
            a.tick(push=push,drop=hold)
            ok=abs(a.x)<math.radians(2) and abs(a.w)<.15 and abs(a.z)<.05 and abs(a.v)<.12
            rows.append((a.time,a.x,a.w,a.z,a.v,a.u,push,a.tau,hold,ok))
            w.writerow(rows[-1])
    def settled(start,stop):
        streak=0
        for k in range(start,stop):
            streak=streak+1 if rows[k][-1] else 0
            if streak>=100:
                return round((k+1-start)/100,2)
    result=dict(max_abs_rail_m=max(abs(row[3]) for row in rows),
                max_abs_force_N=max(abs(row[5]) for row in rows),
                final_error_deg=abs(math.degrees(a.x)),
                start_to_1s_stable_s=settled(0,min(900,len(rows))))
    if not baseline:
        result.update(push_recovery_s=settled(918,drop_at),
                      release_from_down_deg=180-abs(math.degrees(rows[drop_at+339][1])),
                      drop_recovery_s=settled(drop_at+340,len(rows)),
                      final_2s_stable=all(row[-1] for row in rows[-200:]))
        result["pass"]=bool(result["start_to_1s_stable_s"] and result["push_recovery_s"]
                            and result["drop_recovery_s"] and result["release_from_down_deg"]<3
                            and result["final_2s_stable"] and result["max_abs_rail_m"]<2)
    return result

def train(a,seed,path,drop_at):
    b=a.board
    b.ask("R",seed)
    before=b.save()
    assert before[:4]==before[608:612]==b"CFC1"
    assert all(before[k:k+20]==bytes(20) for k in [588,1196])
    (path/"initial.ac7").write_bytes(before)
    stats={"seed":seed,"mujoco":lib.version().decode(),"board":b.info,
           "initial":rollout(a,path/"untrained.csv",True),"training":[]}
    if stats["initial"]["max_abs_force_N"]!=0:
        raise RuntimeError("nonzero initial action")
    for phase,passes in enumerate([180,14]):
        n=b.info["samples"][phase]
        start=time.perf_counter()
        force,x=b.ask("B",phase)
        with (path/f"replay{phase}.csv").open("w",newline="") as fout:
            writer=csv.writer(fout)
            writer.writerow(["theta","omega","rail","v","force","theta2","omega2","rail2","v2"])
            for j in range(n):
                u=struct.unpack("<f",struct.pack("<I",force))[0]
                if not all(map(math.isfinite,(*x,u))) or abs(u)>95:
                    raise ValueError("invalid board proposal")
                lib.reset(*x)
                for _ in range(4-phase):
                    lib.advance(u,0,0)
                lib.state(a.raw)
                xn=(wrap(a.raw[1]-math.pi),*a.raw[2:])
                writer.writerow((*x,u,*xn))
                force,x=b.ask("T",j,xn)
        if force!=0xffffffff:
            raise RuntimeError("sample count")
        print("P4 collected",n,"transitions",flush=True)
        curve=[]
        count=0
        while count<passes:
            batch=min(5 if not phase else 1,passes-count)
            total,(td,us,_,_)=b.ask("U",batch)
            count+=batch
            if total!=count or not math.isfinite(td):
                raise ValueError("bad update")
            curve.append(dict(update=count,td_mse=td,compute_us=us))
        stats["training"].append(dict(phase=phase,wall_s=time.perf_counter()-start,curve=curve))
        print("P4 phase",phase,curve[-1],flush=True)
    trained=b.save()
    if struct.unpack("<2I",trained[-8:])!=(180,14):
        raise ValueError("board counters")
    (path/"policy.ac7").write_bytes(trained)
    stats["sha256"]=digest(trained)
    stats["evaluation"]=rollout(a,path/"trace.csv",drop_at=drop_at)
    stats["policy_frozen"]=b.save()==trained
    (path/"report.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(seed,stats["evaluation"],"frozen",stats["policy_frozen"],flush=True)
    return stats["evaluation"]["pass"] and stats["policy_frozen"]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("seeds",type=int,nargs="*",default=[17,29,43])
    parser.add_argument("--drop-at",type=int,choices=[1300,2100],default=2100)
    parser.add_argument("--out",default="runs")
    args=parser.parse_args()
    if any(not 0<s<2**32 for s in args.seeds):
        parser.error("positive u32 seeds only")
    base=ROOT/args.out
    base.mkdir(parents=True,exist_ok=False)
    a=Arm(model=None)
    try:
        passed=[]
        for seed in args.seeds:
            path=base/str(seed)
            path.mkdir()
            passed.append(train(a,seed,path,args.drop_at))
    finally:
        a.close()
    if not all(passed):
        raise SystemExit("Incomplete swing or recovery. Inspect report.json.")
    print("All seeds passed.")

if __name__=="__main__":
    main()
