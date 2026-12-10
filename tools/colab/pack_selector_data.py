"""Pack learned-selector datasets for the Colab notebook (tools/colab/lsfg5_selector_colab.ipynb).
Each sel_*.npz (from sel_extract.py: per pixel s0, Y, F, truth, ov, ovY, y4, yct, pair) gets ts (each pair's
ts_flow from fNN_cb0.bin) and is written as <out>/<game>.npz; upload <out> to Google Drive.
usage: py pack_selector_data.py <out dir> <sel.npz> <dump dir> [<sel.npz> <dump dir> ...]"""
import struct
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for npz, dump in zip(sys.argv[2::2], sys.argv[3::2]):
    d, dump = dict(np.load(npz)), Path(dump)
    ts = {int(p): struct.unpack_from("<f", (dump / f"f{int(p):02d}_cb0.bin").read_bytes(), 0x1C)[0] for p in np.unique(d["pair"])}
    d["ts"] = np.array([ts[int(p)] for p in d["pair"]], np.float32)
    assert d["F"].shape[1] == 6 and d["F"].shape[2] >= 14 and len(d["ts"]) == len(d["truth"]), "unexpected sel_extract.py layout"
    dst = out / f"{dump.name}.npz"
    np.savez_compressed(dst, **d)
    print(dst, len(d["truth"]), "px,", len(ts), "pairs")
