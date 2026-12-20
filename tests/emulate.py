"""Compare embedded Rust machine code against full PyTorch trajectories."""
import struct
import sys
from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_ARCH_ARM, UC_ARCH_RISCV, UC_MODE_THUMB, UC_MODE_MCLASS, UC_MODE_RISCV32
from unicorn.arm_const import (UC_CPU_ARM_CORTEX_M7, UC_CPU_ARM_CORTEX_M0, UC_ARM_REG_SP, UC_ARM_REG_LR,
                               UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_FPEXC)
from unicorn.riscv_const import UC_RISCV_REG_SP, UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_A0


def run(path):
    with open(path, "rb") as f:
        elf = ELFFile(f)
        hard = bool(elf['e_flags'] & 0x400)
        arm = elf["e_machine"] == "EM_ARM"
        if arm:
            uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
            uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M7 if hard else UC_CPU_ARM_CORTEX_M0)
            if hard:
                uc.reg_write(UC_ARM_REG_FPEXC, 1 << 30)
            sp, lr, pc, rv = UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_R0
        else:
            uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
            sp, lr, pc, rv = UC_RISCV_REG_SP, UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_A0
        uc.mem_map(0, 0x200000)
        for seg in elf.iter_segments():
            if seg["p_type"] == "PT_LOAD":
                uc.mem_write(seg["p_vaddr"], seg.data())
        addr = elf.get_section_by_name(".symtab").get_symbol_by_name("results")[0]["st_value"]
        stop = 0x180000
        uc.reg_write(sp, 0x1f0000)
        uc.reg_write(lr, stop | int(arm))
        try:
            uc.emu_start(elf["e_entry"], stop, count=3000000)
        except Exception:
            print("fault PC", hex(uc.reg_read(pc)))
            raise
        assert uc.reg_read(pc) == stop and uc.reg_read(rv) == 0, (uc.reg_read(pc), uc.reg_read(rv))
        first=struct.unpack("<2f",uc.mem_read(addr,8))
        assert abs(first[0]-.12619123)<2e-5 and abs(first[1]-.13488176)<2e-5
        print(path, "native entry", first)
        exercise(uc, elf, arm, hard, sp, lr, pc, rv, stop)


def exercise(uc, elf, arm, hard, sp, lr, pc, rv, stop):
    from pathlib import Path
    from unicorn.arm_const import UC_ARM_REG_S0
    symbols={s.name:s['st_value'] for s in elf.get_section_by_name('.symtab').iter_symbols()}
    assert not {"malloc","calloc","realloc","free","__rust_alloc","__rust_dealloc"}.intersection(symbols)
    def call(name, *args, dt=None):
        words = list(args)
        if dt is not None:
            bits = struct.unpack("<I", struct.pack("<f", dt))[0]
            if hard:
                uc.reg_write(UC_ARM_REG_S0, bits)
            else:
                words.insert(6, bits)
        n = 4 if arm else 8
        uc.reg_write(lr, stop | int(arm))
        stack = 0x1f0000
        uc.reg_write(sp, stack)
        for j, arg in enumerate(words):
            if j < n:
                uc.reg_write(rv + j, arg)
            else:
                uc.mem_write(stack + 4*(j-n), struct.pack("<I", arg))
        uc.emu_start(symbols[name], stop, count=3000000)
        assert uc.reg_read(pc) == stop
        v = uc.reg_read(rv)
        return v if v < 2**31 else v-2**32

    data,w,x,y,info = 0x80000,0x90000,0xa0000,0xb0000,0xc0000
    root = Path(__file__).resolve().parents[1]
    for model,fixture in [("examples/cfc.lnn","backbone"),("tests/bare.lnn","bare")]:
        blob = (root/model).read_bytes()
        uc.mem_write(data,blob)
        assert call("lnn_info",data,len(blob)-1,info)==-2
        assert call("lnn_info",data,len(blob),info)==0
        i,h,o,steps,n=struct.unpack("<5I",uc.mem_read(info,20))
        assert call("lnn_reset",w,n)==0
        for invalid in (0, x, w, y+1, data):
            assert call("lnn_step",data,len(blob),w,n,x,i,invalid,o,dt=0.01)==-1
        assert call("lnn_step",data,len(blob),w,n-1,x,i,y,o,dt=0.01)==-3
        assert call("lnn_step",data,len(blob),w,n,x,i,y,o,dt=0)==-4
        assert not any(uc.mem_read(w,4*h))
        raw=(root/"tests"/(fixture+".f32")).read_bytes()
        fmt=struct.Struct(f"<{1+i+h+o}f")
        worst_state=worst_output=0.
        for t,row in enumerate(fmt.iter_unpack(raw)):
            uc.mem_write(x,struct.pack(f"<{i}f",*row[1:1+i]))
            assert call("lnn_step",data,len(blob),w,n,x,i,y,o,dt=row[0])==0
            state=struct.unpack(f"<{h}f",uc.mem_read(w,4*h))
            out=struct.unpack(f"<{o}f",uc.mem_read(y,4*o))
            errors=[abs(a-b) for a,b in zip(state+out,row[1+i:])]
            assert all(e<=2e-5 for e in errors),(fixture,t,errors)
            worst_state=max(worst_state,*errors[:h])
            worst_output=max(worst_output,*errors[h:])
        assert t==1023
        print(f"  {fixture}: {t+1} frames, hidden {worst_state:.9g}, output {worst_output:.9g}")
    # Repeat one observation and keep only the output head between episodes.
    blob=(root/"examples/cfc.lnn").read_bytes()
    uc.mem_write(data,blob)
    uc.mem_write(x,struct.pack("<3f",.12,.35,.76))
    target,loss=0xd0000,0xe0000
    uc.mem_write(target,struct.pack("<2f",.3,-.2))
    args=(data,len(blob),w,49)
    assert call("lnn_online_init",*args)==0
    for k in range(50):
        assert call("lnn_reset",w,31)==0
        assert call("lnn_online_step",*args,x,3,y,2,dt=.01)==0
        assert call("lnn_learn",*args,target,2,loss,dt=.08)==0
        value=struct.unpack("<f",uc.mem_read(loss,4))[0]
        if k==0:
            assert abs(value-.071177624)<2e-6
        assert call("lnn_learn",*args,target,2,loss,dt=.08)==-5
    assert abs(value-2.544967e-6)<1e-8
    print("  SGD loss after 50 samples",value)
    # Regression on the 0.1 LNN1 model.
    blob=(root/"examples/model.lnn").read_bytes()
    uc.mem_write(data,blob)
    assert call("lnn_reset",w,25)==0
    uc.mem_write(x,struct.pack("<f",.5))
    assert call("lnn_step",data,len(blob),w,25,x,1,y,1,dt=.02)==0
    assert abs(struct.unpack("<f",uc.mem_read(y,4))[0]-.02727271)<2e-6


if __name__=="__main__":
    from pathlib import Path
    for target in sys.argv[1:] or sorted(Path(__file__).with_name("elf").glob("*.elf")):
        run(target)
