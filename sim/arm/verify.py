"""Re-evaluate frozen P4 checkpoints. No training, no state reset between disturbances."""
import argparse
import json
from train import Arm, ROOT, rollout, digest

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default="results/final")
    ap.add_argument("--out",default="verification")
    args=ap.parse_args()
    base=ROOT/args.out
    base.mkdir(parents=True,exist_ok=False)
    a=Arm(model=None)
    passed=[]
    try:
        for seed in [17,29,43,101,202,303]:
            path=ROOT/args.input/str(seed)
            data=(path/"policy.ac7").read_bytes()
            expected=json.loads((path/"report.json").read_text())["sha256"]
            if digest(data)!=expected:
                raise RuntimeError("checkpoint checksum mismatch")
            a.board.restore(data)
            stats=rollout(a,base/f"{seed}.csv")
            stats.update(seed=seed,sha256=expected,policy_frozen=a.board.save()==data)
            (base/f"{seed}.json").write_text(json.dumps(stats,indent=2)+"\n")
            print(stats,flush=True)
            passed.append(stats["pass"] and stats["policy_frozen"])
    finally:
        a.close()
    if not all(passed):
        raise SystemExit("Review the recovery traces")
    print("Frozen recovery passed")
if __name__=="__main__":
    main()
