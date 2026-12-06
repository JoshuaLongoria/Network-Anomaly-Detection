"""
alert.py — score NEW Zeek connection logs with the trained VAE and flag anomalies.

This is the deployable piece: point it at a fresh conn.log and it prints the
connections that look unusual compared to your normal baseline.

How it stays consistent with training:
  - It refits the preprocessing (log1p, scaler, one-hot columns) and the alert
    threshold from conn_features.csv (your labeled reference), using normal rows
    only -- the exact same steps vae_home.py used.
  - It loads the trained weights from results/vae_conn.pt.
So a connection is scored the same way live as it was in the experiment.

Run:
    python src/alert.py --conn-log /path/to/new/conn.log
    python src/alert.py --conn-log data/home/zeek/current/conn.log --top 30
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gan import FEATURES
from vae_home import VAE

CONN_NUMERIC, CONN_CAT = FEATURES["conn"]


# ----------------------------------------------------------------------
# Build the reference preprocessing + threshold from conn_features.csv
# ----------------------------------------------------------------------
def fit_reference(ref_csv, model_path, pct, K):
    df = pd.read_csv(ref_csv, low_memory=False)
    normal = df["label"] == 0

    num = np.log1p(df[CONN_NUMERIC].clip(lower=0).to_numpy(dtype=float))
    mean = num[normal.to_numpy()].mean(axis=0)
    std = num[normal.to_numpy()].std(axis=0) + 1e-8

    group_cols = [list(pd.get_dummies(df[c].astype(str)).columns) for c in CONN_CAT]
    cat_sizes = [len(g) for g in group_cols]

    model = VAE(len(CONN_NUMERIC), cat_sizes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # threshold = pct-th percentile of scores on the NORMAL reference rows
    X_ref = transform(df, mean, std, group_cols)
    normal_scores = model.score(torch.tensor(X_ref[normal.to_numpy()]), K=K)
    threshold = float(np.percentile(normal_scores, pct))

    print(f"reference {ref_csv}: threshold = {threshold:.3f} "
          f"({pct:.0f}th pct of {int(normal.sum()):,} normal rows)")
    return model, mean, std, group_cols, threshold


def transform(df_raw, mean, std, group_cols):
    """Raw feature rows -> model input, using the reference scaler + one-hot cols."""
    num = np.log1p(df_raw[CONN_NUMERIC].clip(lower=0).to_numpy(dtype=float))
    num = (num - mean) / std
    parts = [num]
    for c, cols in zip(CONN_CAT, group_cols):
        d = pd.get_dummies(df_raw[c].astype(str)).reindex(columns=cols, fill_value=0)
        parts.append(d.to_numpy(dtype=float))
    return np.hstack(parts).astype(np.float32)


# ----------------------------------------------------------------------
# Read a fresh Zeek conn.log into the raw feature columns
# ----------------------------------------------------------------------
def featurize_conn(path):
    df = pd.read_json(path, lines=True)

    def num(col):
        return pd.to_numeric(df.get(col), errors="coerce").fillna(0)

    out = pd.DataFrame({
        "time": pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("America/Chicago"),
        "src": df.get("id.orig_h", "?"),
        "dst": df.get("id.resp_h", "?"),
        "dst_port": num("id.resp_p").astype(int),
        "proto": df.get("proto", "-").fillna("-"),
        "service": df.get("service", "-").fillna("-"),
        "conn_state": df.get("conn_state", "-").fillna("-"),
        "duration": num("duration"),
        "orig_bytes": num("orig_bytes"),
        "resp_bytes": num("resp_bytes"),
        "orig_pkts": num("orig_pkts"),
        "resp_pkts": num("resp_pkts"),
    })
    return out


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn-log", required=True, default="new Zeek conn.log (JSON lines)")
    ap.add_argument("--ref", default="data/home/conn_features.csv",
                    help="labeled reference for scaler + threshold")
    ap.add_argument("--model", default="results/vae_conn.pt")
    ap.add_argument("--pct", type=float, default=95.0, help="threshold percentile of normal")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--top", type=int, default=20, help="how many top alerts to print")
    ap.add_argument("--out", default="results/alerts.csv")
    args = ap.parse_args()

    model, mean, std, group_cols, thr = fit_reference(args.ref, args.model, args.pct, args.K)

    df = featurize_conn(args.conn_log)
    X = transform(df, mean, std, group_cols)
    df["score"] = model.score(torch.tensor(X), K=args.K)
    df["margin"] = df["score"] - thr

    alerts = df[df["score"] > thr].sort_values("score", ascending=False)
    cols = ["time", "src", "dst", "dst_port", "service", "conn_state",
            "resp_bytes", "score", "margin"]
    alerts[cols].to_csv(args.out, index=False)

    print(f"\n{len(df):,} connections scored, {len(alerts):,} flagged "
          f"({len(alerts) / max(len(df), 1):.1%})")
    if len(alerts):
        print(f"\nTop {min(args.top, len(alerts))} alerts:")
        with pd.option_context("display.width", 160, "display.max_columns", None):
            print(alerts[cols].head(args.top).to_string(index=False))
    print(f"\nsaved all alerts to {args.out}")


if __name__ == "__main__":
    main()
