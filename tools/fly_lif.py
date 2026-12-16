"""A minimal whole-brain Drosophila LIF run on the FlyWire v783 connectome.

Parameters are Shiu et al. 2024 (Nature 634:210): LIF, resting/reset -52 mV,
threshold -45 mV, tau_m 20 ms, tau_syn 5 ms, refractory 2.2 ms, delay 1.8 ms,
weight 0.275 mV per synapse.

This is not the paper's Brian2 model - it is a compact numpy re-implementation
used to answer one question: does the whole connectome simulate on this box,
and at what wall-clock cost per simulated second.

  python tools/fly_lif.py --conn C:\\Work\\gguf\\fly\\proofread_connections_783.feather --sim-ms 200 --drive 300
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

V_REST = -52.0
V_TH = -45.0
TAU_M = 20.0
TAU_S = 5.0
T_REF = 2.2
DELAY = 1.8
W_PER_SYN = 0.275
DT = 0.1


def edge_slice(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Flat edge indices for a set of sources, given their CSR slices."""
    counts = ends - starts
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, np.int64)
    base = starts - np.concatenate(([0], np.cumsum(counts)[:-1]))
    return np.arange(total, dtype=np.int64) + np.repeat(base, counts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--sim-ms", type=float, default=200.0)
    ap.add_argument("--drive", type=int, default=300)
    ap.add_argument("--rate", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.monotonic()
    df = pd.read_feather(a.conn)
    t_read = time.monotonic() - t0
    size_mb = Path(a.conn).stat().st_size / 1024 ** 2
    print(f"connectivity: {len(df):,} rows in {t_read:.1f}s ({size_mb:.0f} MB)")
    print("columns:", ", ".join(df.columns))

    pre_col = ("pre_pt_root_id" if "pre_pt_root_id" in df else df.columns[0])
    post_col = ("post_pt_root_id" if "post_pt_root_id" in df
                else df.columns[1])
    w_col = next((c for c in df.columns
                  if "syn" in c.lower() and "count" in c.lower()), None)

    ids = np.union1d(df[pre_col].to_numpy(), df[post_col].to_numpy())
    n = len(ids)
    index = pd.Series(np.arange(n, dtype=np.int32), index=ids)
    src = index.reindex(df[pre_col]).to_numpy(np.int32)
    dst = index.reindex(df[post_col]).to_numpy(np.int32)
    w = ((df[w_col].to_numpy(np.float32) if w_col else
          np.ones(len(df), np.float32)) * W_PER_SYN).astype(np.float32)
    # sign from the predicted neurotransmitter, as in the paper: GABAergic
    # and glutamatergic are inhibitory, cholinergic and the rest excitatory
    if {"gaba_avg", "ach_avg", "glut_avg"} <= set(df.columns):
        inhibit = (df["gaba_avg"].to_numpy(np.float32)
                   + df["glut_avg"].to_numpy(np.float32)) > \
                  df["ach_avg"].to_numpy(np.float32)
        w[inhibit] *= -1.0
        print(f"inhibitory edges: {int(inhibit.sum()):,} "
              f"({100.0 * inhibit.mean():.1f}%)")
    print(f"neurons: {n:,}  edges: {len(src):,}  weight column: {w_col}")

    # group edges by source so a firing neuron's fan-out is one slice
    order = np.argsort(src, kind="stable")
    src, dst, w = src[order], dst[order], w[order]
    src_start = np.searchsorted(src, np.arange(n + 1))
    del order

    steps = int(a.sim_ms / DT)
    delay_steps = max(1, int(round(DELAY / DT)))
    ref_steps = max(1, int(round(T_REF / DT)))
    ring = [np.zeros(n, np.float32) for _ in range(delay_steps + 1)]

    rng = np.random.default_rng(a.seed)
    driven = rng.choice(n, size=min(a.drive, n), replace=False)
    p_spike = a.rate * DT / 1000.0

    v = np.full(n, V_REST, np.float32)
    g = np.zeros(n, np.float32)
    ref = np.zeros(n, np.int32)
    spikes_total = 0

    def fire(sources: np.ndarray, slot: np.ndarray) -> None:
        if sources.size == 0:
            return
        idx = edge_slice(src_start[sources], src_start[sources + 1])
        if idx.size:
            np.add.at(slot, dst[idx], w[idx])

    t0 = time.monotonic()
    for step in range(steps):
        slot = ring[step % (delay_steps + 1)]
        g += slot
        slot.fill(0.0)

        g *= np.float32(np.exp(-DT / TAU_S))
        v += (V_REST - v + g) * np.float32(DT / TAU_M)
        v[ref > 0] = V_REST
        ref -= (ref > 0)

        fired = np.flatnonzero((v >= V_TH) & (ref == 0))
        if fired.size:
            v[fired] = V_REST
            ref[fired] = ref_steps
            spikes_total += int(fired.size)
            fire(fired, ring[(step + delay_steps) % (delay_steps + 1)])

        drive = driven[rng.random(driven.size) < p_spike]
        if drive.size:
            fire(drive, ring[(step + delay_steps) % (delay_steps + 1)])

    wall = time.monotonic() - t0
    wall = time.monotonic() - t0
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from minerva import sysinfo
        mem = sysinfo.process_memory(__import__("os").getpid()) or {}
        rss = round((mem.get("rss_kb") or 0) / 1024)
        commit = round((mem.get("vpeak_kb") or 0) / 1024)
    except Exception:
        rss = commit = 0
    print(f"simulated {a.sim_ms:.0f} ms in {wall:.2f}s wall "
          f"({a.sim_ms / 1000.0 / wall:.2f}x realtime), "
          f"spikes={spikes_total:,}, driven={driven.size}, "
          f"rss={rss}MB commit={commit}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
