"""Uji aljabar --group-weights (14_merge_adapters.py): hasil harus sama dengan jumlah berbobot per kelompok lapisan.
Jalankan dari akar proyek:  python tests/test_group_merge.py   (hanya numpy, tanpa GPU)"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from lora_io import Adapter, save_adapter

tmp = Path(tempfile.mkdtemp())
L, S, G = 7, 4, 3                                  # 7 lapisan -> kelompok [0,0,0,1,1,2,2]? (floor(i*3/7))
mods = [f"base_model.model.model.layers.{i}.{m}" for i in range(L) for m in ("self_attn.q_proj", "mlp.down_proj")]
shape = {m: ((48, 32) if "q_proj" in m else (32, 96)) for m in mods}
def mk(path, seed, r=8, alpha=16):
    g = np.random.default_rng(seed); d = {}
    for p in mods:
        o, i = shape[p]
        d[p] = {"A": g.standard_normal((r, i)).astype(np.float32) * .1, "B": g.standard_normal((o, r)).astype(np.float32) * .1}
    cfg = {"r": r, "lora_alpha": alpha, "base_model_name_or_path": "toy", "target_modules": ["q_proj", "down_proj"], "peft_type": "LORA"}
    save_adapter(d, cfg, path, r)
    c = json.loads((Path(path) / "adapter_config.json").read_text()); c["lora_alpha"] = alpha
    (Path(path) / "adapter_config.json").write_text(json.dumps(c))
dirs = []
for k in range(S):
    mk(tmp / f"a{k}", k); dirs.append(str(tmp / f"a{k}"))
ads = [Adapter(d) for d in dirs]
gw = np.array([[.7, .1, .1, .1], [.25, .25, .25, .25], [.0, .0, .5, .5]])
(tmp / "gw.json").write_text(json.dumps({"groups": gw.tolist()}))
subprocess.check_call([sys.executable, "scripts/14_merge_adapters.py", "--adapters", *dirs, "--group-weights", str(tmp / "gw.json"), "--out", str(tmp / "m")], stdout=subprocess.DEVNULL)
m = Adapter(tmp / "m"); assert m.r == S * 8
groups = [min(G - 1, (i * G) // L) for i in range(L)]
print("kelompok per lapisan:", groups)
for p in mods:
    li = int(p.split("layers.")[1].split(".")[0]); w = gw[groups[li]] / gw[groups[li]].sum()
    ref = sum(wi * a.dense(p) for wi, a in zip(w, ads))
    err = np.abs(m.dense(p) - ref).max(); assert err < 1e-6, (p, err)
# bobot seragam di semua kelompok == merge global seragam
(tmp / "gu.json").write_text(json.dumps({"groups": [[1, 1, 1, 1]] * G}))
subprocess.check_call([sys.executable, "scripts/14_merge_adapters.py", "--adapters", *dirs, "--group-weights", str(tmp / "gu.json"), "--out", str(tmp / "mu")], stdout=subprocess.DEVNULL)
mu = Adapter(tmp / "mu")
for p in mods:
    assert np.abs(mu.dense(p) - sum(a.dense(p) for a in ads) / S).max() < 1e-6
print("OK: group-weights eksak (G=3, L=7) dan setara merge seragam bila bobot sama")
