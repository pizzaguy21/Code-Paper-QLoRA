"""
FASE 5-B: Ukuran kemiripan antar-bahasa dan bobot SimMerge.

Subperintah:
  lexical  : kemiripan leksikal pada kalimat BERPASANGAN (NusaX multi-paralel), data train:
             - chrf  : rata-rata F-score n-gram karakter (n=1..6, simetris) antara kalimat bahasa a dan b
             - vocab : Jaccard himpunan kata (type) antar bahasa
  profile  : (SPAC) kosinus profil n-gram karakter TF-IDF (n=1..4) dari teks SISI SUMBER SAJA, tanpa kalimat berpasangan dan tanpa label:
             profil bahasa sumber dari train (seluruhnya atau separuh --source-pool), profil target dari hanya --n-unlabeled
             kalimat tanpa label. Matriks tidak simetris: baris = target, kolom = sumber.
  adapter  : kosinus ruang-adapter (task vector) = <dW_s, dW_t>_F / (||dW_s|| ||dW_t||), dijumlah atas semua modul,
             dihitung dari matriks kecil r x r (tanpa membentuk dW padat): <dW_s,dW_t> = sum( (B_s^T B_t) * (A_s A_t^T) ) c_s c_t
  cka      : linear CKA (Kornblith dkk., 2019) antar representasi model dasar (mean-pool lapisan tengah) pada kalimat
             sumber berpasangan. Butuh GPU + model dasar.
  weights  : bobot SimMerge dari sebuah matriks kemiripan:
             w_s = softmax_s( z_s / tau ),  z_s = (sigma(t,s) - mean_S sigma) / std_S sigma     (tau -> inf = seragam)

Contoh:
  python scripts/15_similarity.py lexical
  python scripts/15_similarity.py adapter --adapters javanese=outputs/adapters/A sundanese=outputs/adapters/B ...
  python scripts/15_similarity.py cka --model Qwen/Qwen2.5-1.5B-Instruct
  python scripts/15_similarity.py weights --matrix outputs/similarity/lexical_chrf.json --target javanese \
        --sources sundanese balinese minangkabau banjarese --tau 1.0
Keluaran: outputs/similarity/<nama>.json  {"name","langs","matrix"}
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from common_ml import EXTRA_SOURCE, MAIN_LANGS, apply_pool, load_jsonl, split_path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SIM_DIR = Path("outputs/similarity")


# ----------------------------------------------------------------------------- utilitas
def save_matrix(name, langs, M):
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    p = SIM_DIR / f"{name}.json"
    p.write_text(json.dumps({"name": name, "langs": langs, "matrix": np.asarray(M).tolist()}, indent=2), encoding="utf-8")
    print(f"[OK] {p}")
    print("        " + " ".join(f"{l[:6]:>7}" for l in langs))
    for l, row in zip(langs, M):
        print(f"{l[:7]:>7} " + " ".join(f"{v:7.3f}" for v in row))


def sim_weights(sigma, tau):
    """Bobot SimMerge dari vektor kemiripan sumber `sigma` (lihat docstring)."""
    s = np.asarray(sigma, dtype=np.float64)
    if len(s) == 1:
        return np.ones(1)
    sd = s.std()
    if sd < 1e-12 or tau == float("inf"):
        return np.ones(len(s)) / len(s)
    z = (s - s.mean()) / sd
    e = np.exp((z - z.max()) / tau)
    return e / e.sum()


# ----------------------------------------------------------------------------- lexical
def char_f(a: str, b: str, N: int = 6) -> float:
    a, b = a.lower().replace(" ", ""), b.lower().replace(" ", "")
    ps, rs = [], []
    for n in range(1, N + 1):
        ca = Counter(a[i:i + n] for i in range(len(a) - n + 1))
        cb = Counter(b[i:i + n] for i in range(len(b) - n + 1))
        ta, tb = sum(ca.values()), sum(cb.values())
        if ta == 0 or tb == 0:
            continue
        ov = sum((ca & cb).values())
        ps.append(ov / ta)
        rs.append(ov / tb)
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)        # simetris (F1)


def cmd_lexical(args):
    langs = args.langs
    texts = {l: [r["input"] for r in load_jsonl(split_path(l, "train"))] for l in langs}
    n = len(langs)
    M_chrf, M_voc = np.eye(n), np.eye(n)
    vocab = {l: {w for t in texts[l] for w in t.lower().split()} for l in langs}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = texts[langs[i]], texts[langs[j]]
            M_chrf[i, j] = M_chrf[j, i] = float(np.mean([char_f(x, y) for x, y in zip(a, b)]))
            vi, vj = vocab[langs[i]], vocab[langs[j]]
            M_voc[i, j] = M_voc[j, i] = len(vi & vj) / len(vi | vj)
    save_matrix("lexical_chrf", langs, M_chrf)
    save_matrix("lexical_vocab", langs, M_voc)



# ----------------------------------------------------------------------------- profile (SPAC)
def _ngrams(text: str, nmax: int = 4):
    t = " " + " ".join(text.lower().split()) + " "
    c = Counter()
    for n in range(1, nmax + 1):
        for i in range(len(t) - n + 1):
            c[t[i:i + n]] += 1
    return c


def profile_matrix(texts: dict, target_texts: dict, nmax: int = 4):
    """texts[l]: daftar kalimat bahasa l (profil sumber); target_texts[l]: daftar kalimat tanpa label bahasa l
    (profil ketika l menjadi TARGET). IDF dihitung pada gabungan semua kalimat (satuan dokumen = kalimat) dari
    `texts`; TF sublinear (1 + log); vektor dinormalisasi L2. Mengembalikan (langs, M) dengan M[t, s] = cos(u_t, u_s)."""
    langs = list(texts)
    df, n_docs = Counter(), 0
    for l in langs:
        for sent in texts[l]:
            df.update(_ngrams(sent, nmax).keys())
            n_docs += 1
    vocab = {g: i for i, g in enumerate(sorted(df))}
    idf = np.zeros(len(vocab))
    for g, i in vocab.items():
        idf[i] = math.log((1 + n_docs) / (1 + df[g])) + 1.0

    def vec(sents):
        tf = Counter()
        for sent in sents:
            tf.update(_ngrams(sent, nmax))
        v = np.zeros(len(vocab))
        for g, c in tf.items():
            i = vocab.get(g)
            if i is not None:
                v[i] = (1.0 + math.log(c)) * idf[i]
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else v

    U_src = {l: vec(texts[l]) for l in langs}
    U_tgt = {l: vec(target_texts[l]) for l in langs}
    M = np.eye(len(langs))
    for i, t in enumerate(langs):
        for j, s in enumerate(langs):
            if i != j:
                M[i, j] = float(U_tgt[t] @ U_src[s])
    return langs, M


def cmd_profile(args):
    import random
    langs = args.langs
    texts, target_texts = {}, {}
    for l in langs:
        rows = apply_pool(load_jsonl(split_path(l, "train")), args.source_pool)
        texts[l] = [r["input"] for r in rows]
        trows = apply_pool(load_jsonl(split_path(l, "train")), args.target_pool)
        idx = list(range(len(trows)))
        random.Random(args.seed).shuffle(idx)
        target_texts[l] = [trows[i]["input"] for i in idx[:args.n_unlabeled]]
    langs, M = profile_matrix(texts, target_texts)
    save_matrix(args.name, langs, M)

# ----------------------------------------------------------------------------- adapter
def adapter_cosine(adapters: dict):
    from lora_io import Adapter
    langs = list(adapters)
    ads = {l: Adapter(p) for l, p in adapters.items()}
    prefixes = list(ads[langs[0]].modules)
    n = len(langs)
    G = np.zeros((n, n))
    for p in prefixes:
        for i in range(n):
            for j in range(i, n):
                ai, aj = ads[langs[i]], ads[langs[j]]
                Mi, Mj = ai.modules[p], aj.modules[p]
                ip = ai.scale * aj.scale * float(((Mi["B"].T @ Mj["B"]) * (Mi["A"] @ Mj["A"].T)).sum())
                G[i, j] += ip
                if i != j:
                    G[j, i] += ip
    d = np.sqrt(np.diag(G))
    return langs, G / np.outer(d, d)


def cmd_adapter(args):
    ad = dict(kv.split("=", 1) for kv in args.adapters)
    langs, C = adapter_cosine(ad)
    save_matrix(args.name, langs, C)


# ----------------------------------------------------------------------------- CKA
def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den)


def cmd_cka(args):
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    langs = args.langs
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        args.model, device_map={"": 0}, dtype=torch.float16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    model.eval()
    feats = {}
    for l in langs:
        rows = load_jsonl(split_path(l, args.split))[:args.n]
        out = []
        for i in range(0, len(rows), 16):
            enc = tok([r["input"] for r in rows[i:i + 16]], return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                hs = model(**enc, output_hidden_states=True).hidden_states
            h = hs[int(round(args.layer * (len(hs) - 1)))].float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        feats[l] = np.concatenate(out)
        print(f"  fitur {l}: {feats[l].shape}")
    n = len(langs)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = linear_cka(feats[langs[i]], feats[langs[j]])
    save_matrix("cka_base", langs, M)


# ----------------------------------------------------------------------------- weights
def cmd_weights(args):
    d = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    idx = {l: i for i, l in enumerate(d["langs"])}
    M = np.array(d["matrix"])
    sigma = [M[idx[args.target], idx[s]] for s in args.sources]
    tau = float("inf") if args.tau in ("inf", "uniform") else float(args.tau)
    w = sim_weights(sigma, tau)
    rec = {"target": args.target, "sources": args.sources, "matrix": d["name"], "tau": args.tau,
           "sigma": sigma, "weights": w.tolist()}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(" ".join(f"{x:.6f}" for x in w))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_langs = MAIN_LANGS + EXTRA_SOURCE
    p = sub.add_parser("lexical"); p.add_argument("--langs", nargs="+", default=default_langs)
    p = sub.add_parser("profile"); p.add_argument("--langs", nargs="+", default=MAIN_LANGS)
    p.add_argument("--source-pool", default="all", choices=["all", "first", "second"])
    p.add_argument("--target-pool", default="all", choices=["all", "first", "second"])
    p.add_argument("--n-unlabeled", type=int, default=50); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default="profile_cos_u50")
    p = sub.add_parser("adapter"); p.add_argument("--adapters", nargs="+", required=True, help="bahasa=folder")
    p.add_argument("--name", default="adapter_cos")
    p = sub.add_parser("cka"); p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--langs", nargs="+", default=default_langs); p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=500); p.add_argument("--layer", type=float, default=0.5)
    p = sub.add_parser("weights"); p.add_argument("--matrix", required=True); p.add_argument("--target", required=True)
    p.add_argument("--sources", nargs="+", required=True); p.add_argument("--tau", default="1.0")
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    {"lexical": cmd_lexical, "profile": cmd_profile, "adapter": cmd_adapter, "cka": cmd_cka, "weights": cmd_weights}[args.cmd](args)


if __name__ == "__main__":
    main()
