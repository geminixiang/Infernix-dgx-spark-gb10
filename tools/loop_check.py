#!/usr/bin/env python3
"""Compare Infernix's looped-adapter dumps (INFERNIX_LOOP_DUMP) with a float64 numpy reference of the sidecar.

    python3 tools/loop_check.py DUMP_DIR SIDECAR_DIR

The reference transcribes looped_qwen_next/mlx_sidecar.py (MlxLoopedQwen4Adapter.apply_workspace_entry /
apply_mixer, sushi_compat + delta_rms_match) in float64. Infernix rounds the concat input and the rank-R intermediate
to BF16, so the check is on the *update* each op applies (out - input), which a wiring or formula error distorts.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

dump, sidecar = Path(sys.argv[1]), Path(sys.argv[2])
H, S, EPS = 2048, 4, 1e-6


def load_safetensors(path):
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    meta = json.loads(raw[8:8 + n])
    out = {}
    for name, v in meta.items():
        if name == "__metadata__":
            continue
        b, e = v["data_offsets"]
        buf = raw[8 + n + b:8 + n + e]
        if v["dtype"] == "BF16":
            arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F32":
            arr = np.frombuffer(buf, dtype=np.float32)
        else:
            raise ValueError(v["dtype"])
        out[name] = arr.reshape(v["shape"]).astype(np.float64)
    return out


w = load_safetensors(sidecar / "loop_adapter_mlx.safetensors")


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def norm1p(x, weight):
    return x / rms(x) * (1.0 + weight)


def entry(p, anchor, state):
    af, sf = anchor.reshape(-1, S, H), state.reshape(-1, S, H)
    ns, na = norm1p(sf, w["workspace_entry.norm_s.weight"]), norm1p(af, w["workspace_entry.norm_a.weight"])
    s_hat = ns * (rms(af) / rms(ns))
    cat = np.concatenate([ns.reshape(-1, S * H), na.reshape(-1, S * H)], axis=-1)
    delta = ((cat @ w["workspace_entry.entry_a_t"]) @ w["workspace_entry.entry_b_t"]).reshape(-1, S, H)
    delta = delta * (rms(af) / rms(delta))
    out = af + w[f"pass.{p}.workspace_entry.gs_tanh"] * (s_hat - af) + w[f"pass.{p}.workspace_entry.gm"] * delta
    return out.reshape(-1, S * H)


def mixer(p, lid, x, m):
    m4, x4 = m.reshape(-1, S, H), x.reshape(-1, S, H)
    u = norm1p(m4, w[f"mixer.{lid}.norm.weight"]).reshape(-1, S * H)
    delta = ((u @ w[f"mixer.{lid}.mix_a_t"]) @ w[f"mixer.{lid}.mix_b_t"]).reshape(-1, S, H)
    delta = delta * (rms(x4) / rms(delta))
    out = w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] * x4 + w[f"pass.{p}.mixer.{lid}.gamma"] * delta
    return out.reshape(-1, S * H)


def load(tag):
    raw = np.fromfile(dump / f"{tag}.bin", dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, S * H).astype(np.float64)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


ok = True
passes = sorted({int(p.name[1]) for p in dump.glob("p*_entry_out.bin")})
print(f"passes dumped: {passes}, columns: {load('p1_anchor').shape[0]}")
for p in passes:
    a, s, out = load(f"p{p}_anchor"), load(f"p{p}_state"), load(f"p{p}_entry_out")
    want = entry(p, a, s)
    e_upd = rel(out - a, want - a)
    print(f"pass {p} entry    : |update|/|anchor| {np.linalg.norm(want - a) / np.linalg.norm(a):.4f}, "
          f"update rel err {e_upd:.2e}, output rel err {rel(out, want):.2e}")
    ok &= e_upd < 3e-2
    for f in sorted(dump.glob(f"p{p}_mixer*_in.bin")):
        lid = int(f.name.split("mixer")[1].split("_")[0])
        x, y = load(f"p{p}_mixer{lid}_in"), load(f"p{p}_mixer{lid}_out")
        want = mixer(p, lid, x, s)
        m_upd = rel(y - x, want - x)
        print(f"pass {p} mixer {lid:2d}: |update|/|x| {np.linalg.norm(want - x) / np.linalg.norm(x):.4f}, "
              f"update rel err {m_upd:.2e}, output rel err {rel(y, want):.2e}")
        ok &= m_upd < 3e-2
if 2 in passes:
    same = np.array_equal(load("p1_anchor"), load("p2_anchor"))
    print(f"anchor identical across passes: {same}")
    ok &= same
print("(update rel err is dominated by BF16 rounding of the residual; see the sensitivity check below)")


# ---- Sensitivity check: errors against the BF16 rounding floor and against deliberately wrong references ----
def bf16(x):
    a = x.astype(np.float32)
    u = a.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.view(np.float32).astype(np.float64)


def report(name, got, want, wrongs):
    floor = rel(bf16(want), want)
    err = rel(got, want)
    alts = ", ".join(f"{k} {rel(got, v):.2e}" for k, v in wrongs.items())
    # Element-wise: share of BF16 outputs equal to the correctly rounded reference (1 ulp tolerance), and the same
    # share for each deliberately wrong reference. A correct op matches nearly everywhere; wrong ones visibly less.
    def match(v):
        gb, vb = got.astype(np.float32).view(np.uint32) >> 16, bf16(v).astype(np.float32).view(np.uint32) >> 16
        return float(np.mean(np.abs(gb.astype(np.int64) - vb.astype(np.int64)) <= 1))
    m_ok = match(want)
    m_bad = {k: match(v) for k, v in wrongs.items()}
    good = err < 1.05 * floor + 1e-5 and m_ok > 0.99 and all(m_ok - mb > 0.005 for mb in m_bad.values())
    bads = ", ".join(f"{k} {mb:.2%}" for k, mb in m_bad.items())
    print(f"{name:14s} err {err:.2e} (floor {floor:.2e}) | match {m_ok:.2%} vs wrong refs: {bads} -> {'OK' if good else 'SUSPECT'}")
    return good


print("\n== sensitivity ==")
ok2 = True
for p in passes:
    q = 2 if p == 1 else 1
    a, s, out = load(f"p{p}_anchor"), load(f"p{p}_state"), load(f"p{p}_entry_out")
    af, sf = a.reshape(-1, S, H), s.reshape(-1, S, H)
    ns = norm1p(sf, w["workspace_entry.norm_s.weight"])
    s_hat = (ns * (rms(af) / rms(ns))).reshape(-1, S * H)
    gs = w[f"pass.{p}.workspace_entry.gs_tanh"].reshape(-1)
    no_delta = a + gs * (s_hat - a)
    wrongs = {"other-pass": entry(q, a, s), "no-delta": no_delta, "no-state": a + (entry(p, a, s) - no_delta)}
    ok2 &= report(f"p{p} entry", out, entry(p, a, s), wrongs)
    for f in sorted(dump.glob(f"p{p}_mixer*_in.bin")):
        lid = int(f.name.split("mixer")[1].split("_")[0])
        x, y = load(f"p{p}_mixer{lid}_in"), load(f"p{p}_mixer{lid}_out")
        want = mixer(p, lid, x, s)
        kappa_only = (w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] * x.reshape(-1, S, H)).reshape(-1, S * H)
        ok2 &= report(f"p{p} mixer{lid}", y, want, {"other-pass": mixer(q, lid, x, s), "no-delta": kappa_only, "identity": x})
print("SENSITIVITY RESULT:", "PASS" if ok2 else "FAIL")
sys.exit(0 if ok2 else 1)
