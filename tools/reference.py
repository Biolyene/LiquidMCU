"""Generate independent PyTorch/ncps trajectories and a trained deployment example."""
from pathlib import Path
import struct
import torch
from ncps.torch import CfCCell
from liquid import encode_cfc, checkpoint, header, from_checkpoint

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
torch.manual_seed(1701)


def train():
    # A toy 3-channel sensor process with two independently filtered targets.
    cell = CfCCell(3, 8, backbone_layers=1, backbone_units=12)
    head = torch.nn.Linear(8,2)
    opt = torch.optim.Adam(list(cell.parameters())+list(head.parameters()), lr=0.01)
    for _ in range(100):
        opt.zero_grad()
        state, target = torch.zeros(24,8), torch.zeros(24,2)
        loss = 0
        for _ in range(16):
            x = torch.rand(24,3)*2-1
            dt = torch.rand(24,1)*0.12+0.01
            alpha = 1-torch.exp(-dt / torch.tensor([0.1, 0.3]))
            target = target + alpha * (x[:,:2]+0.2*x[:,2:]-target)
            _, state = cell(x,state,dt)
            loss = loss + (head(state)-target).square().mean()
        loss.backward()
        opt.step()
    return cell.eval(),head.eval()


@torch.no_grad()
def trajectory(cell,head,path,steps):
    i,h,o = cell.input_size,cell.hidden_size,head.out_features
    state = torch.zeros(1,h)
    data = bytearray()
    for k in range(steps):
        x = torch.rand(1,i)*2-1
        dt = torch.tensor([[10.0 ** (-4 + 5*((k*31)%101)/100)]])
        if k == 0 and i == 3:
            x, dt = torch.tensor([[0.12,0.35,0.76]]),torch.tensor([[0.01]])
        if k % 71 == 17:
            x *= 10
        _,state = cell(x,state,dt)
        row = torch.cat((dt,x,state,head(state)),dim=1).flatten()
        assert row.numel() == 1+i+h+o and torch.isfinite(row).all()
        data.extend(struct.pack(f"<{row.numel()}f", *row.tolist()))
    path.write_bytes(data)


if __name__ == "__main__":
    ex = ROOT/"examples"
    tests = ROOT/"tests"
    cell,head = train()
    blob = encode_cfc(cell,head)
    checkpoint(cell,head,ex/"cfc.pt")
    assert blob == from_checkpoint(ex/"cfc.pt")
    (ex/"cfc.lnn").write_bytes(blob)
    header(blob,ex/"cfc.h")
    trajectory(cell,head,tests/"backbone.f32",1024)
    bare = CfCCell(2,5,backbone_layers=0).eval()
    linear = torch.nn.Linear(5,3).eval()
    (tests/"bare.lnn").write_bytes(encode_cfc(bare,linear))
    trajectory(bare,linear,tests/"bare.f32",1024)
    print(torch.__version__, "wrote two 1024-frame reference sequences")
