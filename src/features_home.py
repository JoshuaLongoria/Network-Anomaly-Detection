"""
features_home.py

Turn exported Zeek logs into labeled feature rows for the home-network
part of the project (Part B).

Reads:
  data/home/conn_all.csv   (from load_logs.py)
  data/home/dns_all.csv    (from load_logs.py)
  attacks/attack_log.csv   (the answer key you filled in by hand)

Writes:
  data/home/conn_features.csv   one row per connection  (scan / ssh / exfil)
  data/home/dns_features.csv    one row per device per 5-min window (dga / beacon / tunnel)

Both files hold RAW features plus two label columns:
  label   0 = normal, 1 = attack
  attack  the attack name, or "" for normal
Scaling / one-hot encoding is left to the shared preprocess.py so the home
data and UNSW-NB15 go through the exact same preprocessing.
"""

import math
from collections import Counter

import pandas as pd

# ----------------------------------------------------------------------
# Paths and settings
# ----------------------------------------------------------------------
CONN_CSV = "data/home/conn_all.csv"
DNS_CSV = "data/home/dns_all.csv"
ATTACK_LOG = "attacks/attack_log.csv"
OUT_CONN = "data/home/conn_features.csv"
OUT_DNS = "data/home/dns_features.csv"

TZ = "America/Chicago"
WINDOW = "5min"            # size of the DNS aggregation window



CONN_ATTACKS = {"port_scan", "ssh_bruteforce", "exfiltration"}
DNS_ATTACKS = {"dga_lookups", "beacon", "dns_tunnel"}
# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def to_chicago(epoch_seconds):
    """Zeek 'ts' is seconds since 1970 in UTC -> tz-aware Chicago time."""
    return pd.to_datetime(epoch_seconds, unit="s", utc=True).dt.tz_convert(TZ)


def shannon_entropy(s):
    """Randomness of a string's characters. Random names score high."""
    if not s:
        return 0.0
    n = len(s)
    counts = Counter(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def load_attack_windows():
    """
    Read attack_log.csv into a list of
    (attacker_ip, start_time, end_time, attack_name), all tz-aware.
    """
    log = pd.read_csv(ATTACK_LOG)
    windows = []
    for _, row in log.iterrows():
        date = str(row["date"]).strip()
        start = pd.to_datetime(f"{date} {row['start']}").tz_localize(TZ)
        end = pd.to_datetime(f"{date} {row['end']}").tz_localize(TZ)
        if end < start:                      # crossed midnight
            end += pd.Timedelta(days=1)
        windows.append((str(row["attacker_ip"]).strip(), start, end,
                        str(row["attack"]).strip()))
    print(f"attack_log: {len(windows)} attack windows")
    return windows


def label_rows(df, time_col, ip_col, windows):
    """
    Add label (0/1) and attack columns. A row is an attack if its source IP
    matches an attack's attacker_ip AND its time falls inside that window.
    """
    df["label"] = 0
    df["attack"] = ""
    for ip, start, end, name in windows:
        mask = (df[ip_col] == ip) & (df[time_col] >= start) & (df[time_col] <= end)
        df.loc[mask, "label"] = 1
        df.loc[mask, "attack"] = name
    return df


# ----------------------------------------------------------------------
# Connection features (one row per connection)
# ----------------------------------------------------------------------
def build_conn_features(windows):
    df = pd.read_csv(CONN_CSV, low_memory=False)
    df["time"] = to_chicago(df["ts"])

    # Shared subset with UNSW-NB15. Fill Zeek's missing values with 0 / "-".
    num_cols = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0)

    out = pd.DataFrame({
        "time": df["time"],
        "src": df["id.orig_h"],
        "dst": df["id.resp_h"],
        "dst_port": pd.to_numeric(df.get("id.resp_p"), errors="coerce").fillna(0).astype(int),
        "proto": df.get("proto", "-").fillna("-"),
        "service": df.get("service", "-").fillna("-"),
        "conn_state": df.get("conn_state", "-").fillna("-"),
        "duration": df["duration"],
        "orig_bytes": df["orig_bytes"],
        "resp_bytes": df["resp_bytes"],
        "orig_pkts": df["orig_pkts"],
        "resp_pkts": df["resp_pkts"],
    })
    conn_windows = [w for w in windows if w[3] in CONN_ATTACKS]
    out = label_rows(out, "time", "src", conn_windows)
    out.to_csv(OUT_CONN, index=False)
    report("conn", out)


# ----------------------------------------------------------------------
# DNS features (one row per device per 5-minute window)
# ----------------------------------------------------------------------
def build_dns_features(windows):
    df = pd.read_csv(DNS_CSV, low_memory=False)
    df["time"] = to_chicago(df["ts"])
    df["query"] = df.get("query", "").fillna("").astype(str)
    df["qtype_name"] = df.get("qtype_name", "").fillna("")
    df["rcode_name"] = df.get("rcode_name", "").fillna("")

    # per-query helpers
    df["qlen"] = df["query"].str.len()
    df["entropy"] = df["query"].map(shannon_entropy)
    df["is_txt"] = (df["qtype_name"] == "TXT").astype(int)
    df["is_nx"] = (df["rcode_name"] == "NXDOMAIN").astype(int)

    df["window"] = df["time"].dt.floor(WINDOW)
    client = "id.orig_h"

    g = df.groupby([client, "window"])
    feat = g.agg(
        n_queries=("query", "size"),
        n_unique_domains=("query", "nunique"),
        frac_nxdomain=("is_nx", "mean"),
        frac_txt=("is_txt", "mean"),
        avg_qlen=("qlen", "mean"),
        avg_entropy=("entropy", "mean"),
    ).reset_index().rename(columns={client: "client"})

    # Label each window: attacker IP + window touched by an attack.
    feat["label"] = 0
    feat["attack"] = ""
    for ip, start, end, name in windows:
        if name not in DNS_ATTACKS:
            continue
        wstart, wend = start.floor(WINDOW), end.floor(WINDOW)
        mask = (feat["client"] == ip) & (feat["window"] >= wstart) & (feat["window"] <= wend)
        feat.loc[mask, "label"] = 1
        feat.loc[mask, "attack"] = name

    feat.to_csv(OUT_DNS, index=False)
    report("dns", feat)


# ----------------------------------------------------------------------
# Sanity-check printout
# ----------------------------------------------------------------------
def report(name, df):
    n = len(df)
    n_attack = int(df["label"].sum())
    print(f"\n{name}_features: {n:,} rows, {n_attack:,} attack, {n - n_attack:,} normal")
    if n_attack:
        by_type = df[df["label"] == 1]["attack"].value_counts()
        for attack, count in by_type.items():
            print(f"    {attack:<16} {count:,}")


def main():
    windows = load_attack_windows()
    build_conn_features(windows)
    build_dns_features(windows)
    print("\nDone. Wrote conn_features.csv and dns_features.csv.")


if __name__ == "__main__":
    main()