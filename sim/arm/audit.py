"""Recompute the acceptance metrics from the frozen MuJoCo traces. No board access."""
import csv
import hashlib
import json
import math
from pathlib import Path

root=Path(__file__).resolve().parent
def check(path):
    stats=json.loads((path/"report.json").read_text())
    policy=(path/"policy.ac7").read_bytes()
    assert hashlib.sha256(policy).hexdigest()==stats["sha256"]
    assert stats["policy_frozen"] and stats["evaluation"]["pass"]
    assert stats["initial"]["max_abs_force_N"]==0 and stats["initial"]["final_error_deg"]==180
    assert stats["board"]["samples"]==[256,1536]
    for phase,n in enumerate([256,1536]):
        with (path/f"replay{phase}.csv").open() as f:
            assert len(list(csv.DictReader(f)))==n
    with (path/"trace.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==3400
    ok=[]
    for k,r in enumerate(rows):
        assert abs(float(r["seconds"])-(k+1)*.01)<.00001
        assert abs(float(r["newtons"]))<=95 and abs(float(r["rail_m"]))<2
        assert float(r["push"])==(12 if 900<=k<918 else 0)
        assert (r["hold"]=="True")== (2100<=k<2440)
        if not (900<=k<918 or 2100<=k<2440):
            assert float(r["external_torque"])==0.
        ok.append(all(abs(float(r[key]))<limit for key,limit in (
            ("angle_rad",math.radians(2)),("omega",.15),("rail_m",.05),("velocity",.12))))
    assert all(ok[-200:])
    assert abs(abs(float(rows[2439]["angle_rad"]))-math.pi)<math.radians(.001)
    for a,b,key in ((0,900,"start_to_1s_stable_s"),(918,2100,"push_recovery_s"),(2440,3400,"drop_recovery_s")):
        first=next(i for i in range(a+100,b+1) if all(ok[i-100:i]))
        assert (first-a)/100==stats["evaluation"][key]
    print(path.name,"verified")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    for seed in [17,29,43,101,202,303]:
        folder=root/"results/final"/str(seed)
        check(folder)
        if seed in (17,29,43):
            assert (folder/"policy.ac7").read_bytes()==(root/"results/p4"/str(seed)/"policy.ac7").read_bytes()
    assert (root/"policy.ac7").read_bytes()==(root/"results/final/17/policy.ac7").read_bytes()
