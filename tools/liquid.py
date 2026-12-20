"""LiquidMCU host tools. Importing this file does not require PyTorch."""
import argparse
import math
from pathlib import Path
import struct


def inspect_model(blob):
    if len(blob) < 12:
        raise ValueError("short model")
    magic, i, h, o, b = struct.unpack_from("<4s4H", blob)
    if not all(1 <= n <= 4096 for n in (i, h, o)):
        raise ValueError("invalid dimensions")
    if magic == b"CFC1" and b <= 4096:
        count = b*(i+h+1) + 4*h*((b or i+h)+1) + o*(h+1)
        work = 2*h + b + o
    elif magic == b"LNN1" and 1 <= b <= 64:
        count = h*(i+h+3) + o*(h+1)
        work = 3*h + o
        if len(blob) == 12 + count*4 and any(
            struct.unpack_from("<f", blob, 12+4*j*(i+h+3))[0] <= 0 for j in range(h)
        ):
            raise ValueError("invalid leak")
    else:
        raise ValueError("unsupported format or configuration")
    if len(blob) != 12 + count*4 or any(not math.isfinite(x) for x, in
                                         struct.iter_unpack("<f", memoryview(blob)[12:])):
        raise ValueError("invalid payload")
    return magic.decode(), i, h, o, work


def header(blob, path):
    kind, i, h, o, n = inspect_model(blob)
    rows = ["    " + ", ".join(f"0x{x:02x}" for x in blob[k:k+12]) + ","
            for k in range(0, len(blob), 12)]
    Path(path).write_text("\n".join([
        "#pragma once", "#include <stdint.h>",
        f"// {kind} | {len(blob)} bytes of weights and header",
        f"enum {{ LIQUID_I={i}, LIQUID_H={h}, LIQUID_O={o}, LIQUID_WORK={n} }};",
        "static const uint8_t weights[] = {", *rows, "};", ""
    ]), encoding="ascii")


def encode_cfc(cell, readout):
    """Export an actual ncps CfCCell + torch.nn.Linear pair, in evaluation mode."""
    import torch
    from ncps.torch.cfc_cell import CfCCell, LeCun
    if type(cell) is not CfCCell or cell.mode != "default" or cell.sparsity_mask is not None:
        raise ValueError("requires dense ncps CfCCell in default mode")
    if cell.training or readout.training:
        raise ValueError("call eval() on both modules before export")
    i, h = cell.input_size, cell.hidden_size
    if type(readout) is not torch.nn.Linear or readout.in_features != h:
        raise ValueError("expected Linear(hidden_size, outputs)")
    o = readout.out_features
    b = 0
    if cell.backbone_layers:
        if cell.backbone_layers != 1 or len(cell.backbone) != 2 or type(cell.backbone[1]) is not LeCun:
            raise ValueError("supported backbone: none or one lecun_tanh layer")
        b = cell.backbone[0].out_features
    if not all(1 <= n <= 4096 for n in (i,h,o)) or not 0 <= b <= 4096:
        raise ValueError("dimensions out of range")

    def rows(layer, width, height):
        if (type(layer) is not torch.nn.Linear or layer.bias is None or
                tuple(layer.weight.shape) != (height, width) or tuple(layer.bias.shape) != (height,)):
            raise ValueError("invalid linear layer")
        data = torch.cat((layer.bias[:, None], layer.weight), dim=1).detach().cpu().float()
        if not torch.isfinite(data).all():
            raise ValueError("nonfinite weights")
        return data

    parts = [struct.pack("<4s4H", b"CFC1", i, h, o, b)]
    if b:
        parts.append(rows(cell.backbone[0], i+h, b).numpy().astype("<f4").tobytes())
    heads = [rows(layer, b or i+h, h) for layer in
             (cell.ff1, cell.ff2, cell.time_a, cell.time_b)]
    parts.append(torch.stack(heads, dim=1).numpy().astype("<f4").tobytes())
    parts.append(rows(readout, h, o).numpy().astype("<f4").tobytes())
    blob = b"".join(parts)
    inspect_model(blob)
    return blob


def checkpoint(cell, readout, path):
    import torch
    blob = encode_cfc(cell, readout)
    torch.save(dict(format="liquidmcu.cfc.v1", dims=struct.unpack_from("<4H", blob, 4),
                    cell=cell.state_dict(), readout=readout.state_dict()), path)


def from_checkpoint(path):
    import torch
    from ncps.torch import CfCCell
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != "liquidmcu.cfc.v1":
        raise ValueError("expected checkpoint saved by liquid.checkpoint")
    i,h,o,b = ck["dims"]
    if not all(type(n) is int and 1 <= n <= 4096 for n in (i,h,o)) or type(b) is not int or not 0 <= b <= 4096:
        raise ValueError("invalid checkpoint dimensions")
    cell = CfCCell(i,h,backbone_layers=int(b > 0),backbone_units=b)
    readout = torch.nn.Linear(h,o)
    cell.load_state_dict(ck["cell"])
    readout.load_state_dict(ck["readout"])
    return encode_cfc(cell.eval(),readout.eval())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export","inspect","header"])
    parser.add_argument("input", type=Path)
    parser.add_argument("-o","--output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        data = from_checkpoint(args.input)
        (args.output or args.input.with_suffix(".lnn")).write_bytes(data)
    else:
        data = args.input.read_bytes()
    if args.action == "header":
        header(data, args.output or args.input.with_suffix(".h"))
    kind, i,h,o,n = inspect_model(data)
    print(f"{kind} {i} -> {h} -> {o}, model {len(data)} bytes, arena {n} floats ({4*n} bytes)")


if __name__ == "__main__":
    main()
