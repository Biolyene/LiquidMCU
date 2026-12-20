"""Pack a dense LTC cell from JSON or nested lists into LNN1."""
import argparse
import json
import math
import struct
from pathlib import Path


def encode(m):
    i, h, o, s = len(m["wx"][0]), len(m["leak"]), len(m["by"]), m["substeps"]
    if not (all(1 <= d <= 4096 for d in (i, h, o)) and type(s) is int and 1 <= s <= 64):
        raise ValueError("unsupported dimensions or substeps")
    for key in ("a", "bias", "wx", "wh"):
        if len(m[key]) != h:
            raise ValueError(key)
    for key, rows, cols in (("wx", h, i), ("wh", h, h), ("wy", o, h)):
        if len(m[key]) != rows or any(len(r) != cols for r in m[key]):
            raise ValueError(key)
    buf = bytearray(struct.pack("<4s4H", b"LNN1", i, h, o, s))

    def append(values, neuron=False):
        raw = struct.pack("<%df" % len(values), *values)
        floats = struct.unpack("<%df" % len(values), raw)
        if not all(map(math.isfinite, floats)) or (neuron and floats[0] <= 0):
            raise ValueError("invalid coefficient or nonpositive leak")
        buf.extend(raw)

    for j in range(h):
        append([m["leak"][j], m["a"][j], m["bias"][j], *m["wx"][j], *m["wh"][j]], True)
    for j in range(o):
        append([m["by"][j], *m["wy"][j]])
    return bytes(buf)


def export(model, prefix):
    prefix = Path(prefix)
    blob = encode(model)
    prefix.with_suffix(".lnn").write_bytes(blob)
    _, i, h, o, s = struct.unpack_from("<4s4H", blob)
    rows = ["    " + ", ".join("0x%02x" % b for b in blob[k:k+12]) + ","
            for k in range(0, len(blob), 12)]
    header = ["#pragma once", "#include <stdint.h>",
              f"enum {{ MODEL_I = {i}, MODEL_H = {h}, MODEL_O = {o}, MODEL_STEPS = {s} }};",
              "static const uint8_t model_data[] = {", *rows, "};", ""]
    prefix.with_suffix(".h").write_text("\n".join(header), encoding="ascii")
    print(f"{i} -> {h} -> {o}, {s} substeps, {len(blob)} bytes, {4*(3*h+o)} B work")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    export(json.loads(args.json.read_text(encoding="utf8")), args.prefix)
