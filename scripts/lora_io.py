"""
Pembaca/penulis adapter LoRA (format PEFT: adapter_model.safetensors + adapter_config.json) berbasis numpy.
Sengaja tanpa torch/safetensors agar aljabar merging dapat diuji di mana saja; format safetensors sederhana:
  [8 byte little-endian: panjang header][header JSON][data mentah], offset data relatif terhadap akhir header.
Mendukung F32 dan F16 (adapter dari skrip 13 disimpan fp32).
"""
import json
import struct
from pathlib import Path

import numpy as np

_DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
_DT_REV = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16", np.dtype(np.float64): "F64"}


def read_safetensors(path):
    raw = Path(path).read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in _DT:
            raise ValueError(f"dtype {info['dtype']} pada tensor {name} belum didukung (hanya F32/F16/F64). "
                             "Simpan adapter dalam fp32.")
        s, e = info["data_offsets"]
        arr = np.frombuffer(raw[base + s:base + e], dtype=_DT[info["dtype"]]).reshape(info["shape"])
        out[name] = arr.astype(np.float32)            # semua aljabar dalam fp32
    return out


def write_safetensors(tensors: dict, path):
    header, chunks, off = {}, [], 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        if a.dtype not in _DT_REV:
            a = a.astype(np.float32)
        b = a.tobytes()
        header[name] = {"dtype": _DT_REV[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        chunks.append(b)
        off += len(b)
    header["__metadata__"] = {"format": "pt"}
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h += b" " * ((8 - len(h) % 8) % 8)               # penyelarasan 8 byte
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in chunks:
            f.write(b)


class Adapter:
    """modules: {prefix: {'A': (r,in), 'B': (out,r)}}; scale = alpha/r (atau alpha/sqrt(r) bila rsLoRA)."""

    def __init__(self, path):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "adapter_config.json").read_text(encoding="utf-8"))
        tensors = read_safetensors(self.path / "adapter_model.safetensors")
        self.modules = {}
        for k, v in tensors.items():
            if ".lora_A." in k:
                self.modules.setdefault(k.split(".lora_A.")[0], {})["A"] = v
            elif ".lora_B." in k:
                self.modules.setdefault(k.split(".lora_B.")[0], {})["B"] = v
            else:
                raise ValueError(f"Tensor non-LoRA di {path}: {k} (modul bias/embedding tidak didukung).")
        bad = [p for p, m in self.modules.items() if "A" not in m or "B" not in m]
        if bad:
            raise ValueError(f"Pasangan A/B tidak lengkap: {bad[:3]}")
        self.r = int(self.cfg["r"])
        alpha = float(self.cfg.get("lora_alpha", self.r))
        self.scale = alpha / (self.r ** 0.5 if self.cfg.get("use_rslora") else self.r)

    def dense(self, prefix):
        m = self.modules[prefix]
        return self.scale * (m["B"] @ m["A"])         # Delta W, bentuk (out, in)


def save_adapter(modules: dict, base_cfg: dict, out_dir, r: int, extra_meta=None):
    """Simpan adapter hasil gabungan dengan scaling = 1 (lora_alpha = r)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for prefix, m in modules.items():
        tensors[prefix + ".lora_A.weight"] = m["A"].astype(np.float32)
        tensors[prefix + ".lora_B.weight"] = m["B"].astype(np.float32)
    write_safetensors(tensors, out / "adapter_model.safetensors")
    cfg = dict(base_cfg)
    cfg.update({"r": int(r), "lora_alpha": int(r), "use_rslora": False})
    for k in ("rank_pattern", "alpha_pattern"):
        cfg.pop(k, None)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if extra_meta is not None:
        (out / "merge_meta.json").write_text(json.dumps(extra_meta, indent=2, ensure_ascii=False), encoding="utf-8")
