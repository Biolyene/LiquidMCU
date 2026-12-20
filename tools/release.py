"""Local v0.7 SDK and library source archives. Only the full archive includes the P4 demo and checkpoints."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import subprocess

root=Path(__file__).resolve().parents[1]
version="0.7.0"
prefix=f"LiquidMCU-{version}"
files=subprocess.check_output(["git","ls-files","-z"],cwd=root).decode().split("\0")
files = sorted({key for key in files if key and (root / key).is_file()} | {"LICENSE-MIT", "CITATION.cff", "AUTHORS.md"})
def pack(sdk):
    dest=root.parent/(prefix+("-SDK" if sdk else "")+".zip")
    entries={"README.md":(root/"docs/TRAIN.md").read_bytes()}
    for key in files:
        if not key or (sdk and key.startswith('bindings/arduino/')): continue
        shared=key.startswith(("lib/","bindings/","notices/","LICENSE-","win64/"))
        shared |= key.startswith(("src/", "crates/", "Cargo.", "tests/p4/", "docs/P4-", "examples/window.", "examples/actor_critic.", "docs/AC07.md"))
        shared |= key in {"AUTHORS.md", "CITATION.cff", "examples/cfc.h", "examples/cfc.lnn", "examples/liquidmcu.py", "run-window.cmd"}
        source=key.startswith(("sim/arm/","src/","crates/","examples/","tools/","tests/","docs/","Cargo.","run-"))
        if not shared and (sdk or not source):continue
        if key.startswith("tests/elf/") or key in {
            "examples/ac.rs","tests/ac.rs","tests/bptt.rs","crates/liquid-core/src/ac.rs",
            "crates/liquid-core/src/bptt.rs","tools/release.py"}:continue
        data=(root/key).read_bytes()
        if key.endswith(".rs"):data=data.replace(b"\r\n",b"\n")
        if key=="crates/liquid-core/src/lib.rs":
            data=data.replace(b"pub mod ac;\n",b"").replace(b"pub mod bptt;\n",b"")
        if key=="crates/liquid-ffi/src/lib.rs":
            data=data.split(b'#[cfg(feature = "experiments")]')[0].rstrip()+b"\n"
        if key=="crates/liquid-ffi/Cargo.toml":
            data=data.split(b"[features]")[0].rstrip()+b"\n"
        entries[key]=data
    entries["SHA256SUMS"]=("\n".join(hashlib.sha256(v).hexdigest()+"  "+k for k,v in sorted(entries.items()))+"\n").encode()
    with ZipFile(dest,"w",compression=ZIP_DEFLATED) as z:
        for k,v in sorted(entries.items()):z.writestr(prefix+"/"+k,v)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(z.read(prefix+"/"+k)==v for k,v in entries.items())
    print(dest,len(entries),hashlib.sha256(dest.read_bytes()).hexdigest())

pack(False)
pack(True)

# Self-contained runtime demo, no training log dependencies outside this folder.
dest=root.parent/(prefix+"-P4-Arm.zip")
with ZipFile(dest,"w",compression=ZIP_DEFLATED) as z:
    for key in sorted(files):
        if key.startswith("sim/arm/") or key.startswith(("LICENSE-","notices/")):
            z.write(root/key,prefix+"/"+key)
    z.writestr(prefix+"/README.md","Open [sim/arm/README.md](sim/arm/README.md) for setup and [Start.cmd](sim/arm/Start.cmd) for the viewer. Rebuilding firmware requires the full source package.\n")
with ZipFile(dest) as z:
    assert z.testzip() is None
print(dest,hashlib.sha256(dest.read_bytes()).hexdigest())
