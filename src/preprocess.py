"""Preprocessing entry point for UNSW-NB15 and home-network features.

Planned steps: one-hot encode categorical columns, apply log1p to skewed
numeric columns, and fit scaling parameters using normal training rows only.
"""
import argparse
import json
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
from typing import List, Dict

Category_Cols = ["proto", "service", "state"]
Drop_Cols = ["id", "attack_cat", "label"]
Unknown = "unknown"
Unknown_Idx = 0
Skew_Threshold = 1.0

Shared_Numeric = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]

#Approximate Zeek conn_state -> UNSW-NB15 (Argus) state mapping
#Tools define states differently, so this is a best-effort mapping
#State values listed in vocab.json after running UNSW-NB15 preprocessing on the training data
ZEEK_TO_UNSW_STATE = {
    "S0": "REQ",     # attempt seen, no reply
    "S1": "CON",     # established, not closed
    "S2": "CON",
    "S3": "REQ",     # established, closed
    "SF": "REQ",     # established, closed
    "REJ": "REQ",    # rejected connection attempt
    "RSTO": "REQ",   # established, remote host aborted
    "RSTR": "REQ",   # established, local host aborted
    "RSTOS0": "REQ", # attempt seen, no reply
    "RSTRH": "REQ",  # established, local host aborted
    "SH": "REQ",     # established, not closed
    "SHR": "REQ"     # established, not closed
}

#Vocab class to handle categorical features (same ids as the embedding Vocab)
def clean(s: pd.Series, col: str) -> pd.Series:
    s = s.astype(str).str.strip().str.lower()
    if col == "service":
        s = s.replace({"-": "none", "": "none", "nan": "none"})
    return s

class Vocab:
    #Maps each unique value in a categorical feature to an integer index
    def __init__(self, col: List[str] = Category_Cols, min_freq: int = 1):
        self.cols = list(col)
        self.min_freq = min_freq
        self.stoi: Dict[str, Dict[str, int]] = {}

    def fit(self, df: pd.DataFrame) -> "Vocab":
        #Builds a mapping from each categorical value to an integer index; rare values are mapped to unknown
        for col in self.cols:
            counts = Counter(clean(df[col], col)) #Keep categories that appear at least min_freq times; sort by frequency then alphabetically
            kept = sorted((v for v, c in counts.items() if c >= self.min_freq),
            key = lambda v: (-counts[v], v), )
            self.stoi[col] = {Unknown: Unknown_Idx, **{v: i + 1 for i, v in enumerate(kept)}}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        #One-hot encodes every column; unseen/rare values fall into the unknown column
        out = []
        for col in self.cols:
            m = self.stoi[col]
            ids = clean(df[col], col).map(m).fillna(Unknown_Idx).astype("int64").to_numpy()
            hot = np.zeros((len(df), len(m)), dtype="float32")
            hot[np.arange(len(df)), ids] = 1.0
            names = [f"{col}_{v}" for v, _ in sorted(m.items(), key=lambda kv: kv[1])]
            out.append(pd.DataFrame(hot, columns=names, index=df.index))
        return pd.concat(out, axis=1)
    
    #Report the number of catergorires (including Unknown)for each column
    #Saves the vocab mapping to a JSON file
    @property
    def sizes(self) -> List[int]:
        return [len(self.stoi[col]) for col in self.cols] 
    def save(self, path: str) -> None:
        Path(path).write_text(
            json.dumps({"cols": self.cols, "min_freq": self.min_freq, "stoi": self.stoi}, indent=2)
        )

    #Read the saved vocab configuration from a JSON file 
    #Recreate the Vocab object with the original columns, min_freq, and mapping
    #Restore the fittied mapping so new date uses the same category indices as the original training data
    @classmethod
    def load(cls, path: str) -> "Vocab":
        d = json.loads(Path(path).read_text())
        v = cls(d["cols"], d["min_freq"])
        v.stoi = d["stoi"]
        return v
    
    def _log_numeric(df: pd.DataFrame, num_cols: List[str], log_cols: List[str]) -> pd.DataFrame:
        x = df[num_cols].astype("float64").copy()
        if log_cols:
            x[log_cols] = np.log1p(x[log_cols].clip(lower=0.0))
        return x


def preprocess_unsw(train_csv: str, test_csv: str, out_dir: str = "processed_unsw", min_freq: int = 5) -> None:
    """Load, transform, and save UNSW-NB15 train/test features."""
    train, test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    num_cols = [c for c in train.columns if c not in Category_Cols + Drop_Cols]
    normal = train[train["label"] == 0]

    #One-hot encode categorical columns (vocab fit on train ONLY)
    vocab = Vocab(min_freq=min_freq).fit(train)
    cat_train, cat_test = vocab.transform(train), vocab.transform(test)

    #log1p on skewed, non-negative numeric columns (skew measured on normal rows)
    skew = normal[num_cols].skew()
    nonneg = (train[num_cols].min() >= 0) & (test[num_cols].min() >= 0)
    log_cols = [c for c in num_cols if skew[c] > Skew_Threshold and nonneg[c]]

    #Work on a copy of the numeric columns to avoid modifying the original DataFrames
    #Apply log1p to the selected columns and return a new DataFrame with the transformed values
    def log_numeric(df: pd.DataFrame) -> pd.DataFrame:
        x = df[num_cols].astype("float64").copy()
        x[log_cols] = np.log1p(x[log_cols])
        return x

    num_train, num_test = log_numeric(train), log_numeric(test)

    #Scaling parameters fit on normal training rows only
    mean = num_train.loc[normal.index].mean()
    std = num_train.loc[normal.index].std(ddof=0).replace(0.0, 1.0)
    num_train, num_test = (num_train - mean) / std, (num_test - mean) / std

    #Assemble and save
    #Combine scalled numeric with one-hot categorical features; ensure the same column order in train and test
    #Verify that training and test metrices have identical columns; 
    #Create output directory if it doesn't exist; save vocab, features, labels, and artifacts to files
    X_train = pd.concat([num_train, cat_train], axis=1)
    X_test = pd.concat([num_test, cat_test], axis=1)
    assert list(X_train.columns) == list(X_test.columns)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab.save(str(out / "vocab.json"))
    is_normal = (train["label"] == 0).to_numpy()
    X_tr = X_train.to_numpy(dtype="float32")

    np.save(out / "X_train.npy", X_tr)
    np.save(out / "X_train_normal.npy", X_tr[is_normal])
    np.save(out / "y_train.npy", train["label"].to_numpy(dtype="int64"))
    np.save(out / "X_test.npy", X_test.to_numpy(dtype="float32"))
    np.save(out / "y_test.npy", test["label"].to_numpy(dtype="int64"))
    np.save(out / "attack_cat_train.npy", train["attack_cat"].astype(str).to_numpy())
    np.save(out / "attack_cat_test.npy", test["attack_cat"].astype(str).to_numpy())
    (out / "artifacts.json").write_text(json.dumps({
        "feature_columns": list(X_train.columns),
        "numeric_columns": num_cols,
        "log1p_columns": log_cols,
        "scaler_mean": mean.to_dict(),
        "scaler_std": std.to_dict(),
    }, indent=2))

    #Print short summary so the user can verify the preprocessing steps and the output files
    print(f"features: {X_tr.shape[1]} ({len(num_cols)} numeric, {cat_train.shape[1]} one-hot)")
    print("vocab sizes (incl. unknown):", dict(zip(vocab.cols, vocab.sizes)))
    print(f"log1p applied to {len(log_cols)} columns")
    print(f"train: {X_tr.shape}  (normal: {int(is_normal.sum())})   test: {X_test.shape}")
    print(f"saved to {out.resolve()}")

#Home Network (Zeek conn.log) preprocessing is not implemented yet
def read_zeek_conn(path: str) -> pd.DataFrame:
    text = Path(path).read_text().splitlines()
    body = [ln for ln in text if ln and not ln.startswith("#")]
    if not body:
        raise ValueError(f"{path} has no connection rows")
    if body[0].lstrip().startswith("{"):
        return pd.DataFrame([json.loads(ln) for ln in body])
    fields = next(ln.split("\t")[1:] for ln in text if ln.startswith("#fields"))
    rows = [ln.split("\t") for ln in body]
    return pd.DataFrame(rows, columns=fields).replace({"-": np.nan, "(empty)": np.nan})


def zeek_to_unsw_frame(raw: pd.DataFrame) -> pd.DataFrame:
    def num(*names):
        for n in names:
            if n in raw:
                return pd.to_numeric(raw[n], errors="coerce").fillna(0.0)
        return pd.Series(0.0, index=raw.index)

    df = pd.DataFrame(index=raw.index)
    df["dur"] = num("duration")
    df["spkts"] = num("orig_pkts")
    df["dpkts"] = num("resp_pkts")
    df["sbytes"] = num("orig_ip_bytes", "orig_bytes")
    df["dbytes"] = num("resp_ip_bytes", "resp_bytes")
    df["proto"] = raw["proto"].fillna("-")
    # Zeek can list several services ("ssl,http"); use the first
    df["service"] = raw["service"].fillna("-").astype(str).str.split(",").str[0] if "service" in raw else "-"
    df["state"] = raw["conn_state"].map(lambda s: ZEEK_TO_UNSW_STATE.get(str(s), "INT"))
    return df

def preprocess_home(conn_log: str, out_dir: str = "processed_home", artifacts_dir: str = "processed_unsw", refit: bool = False, name: str = "home", min_freq: int = 1) -> None:
    raw = read_zeek_conn(conn_log)
    df = zeek_to_unsw_frame(raw)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if refit:
        num_cols = list(Shared_Numeric)
        vocab = Vocab(min_freq=min_freq).fit(df)
        skew = df[num_cols].skew()
        nonneg = df[num_cols].min() >= 0
        log_cols = [c for c in num_cols if skew[c] > Skew_Threshold and nonneg[c]]
        num = _log_numeric(df, num_cols, log_cols)
        mean = num.mean()
        std = num.std(ddof=0).replace(0.0, 1.0)
        vocab.save(str(out / "vocab.json"))
        art = {"numeric_columns": num_cols, "log1p_columns": log_cols,
               "scaler_mean": mean.to_dict(), "scaler_std": std.to_dict()}
    else:
        art_dir = Path(artifacts_dir)
        art = json.loads((art_dir / "artifacts.json").read_text())
        vocab = Vocab.load(str(art_dir / "vocab.json"))
        num_cols = [c for c in art["numeric_columns"] if c in Shared_Numeric]
        log_cols = [c for c in art["log1p_columns"] if c in num_cols]
        mean = pd.Series(art["scaler_mean"])[num_cols]
        std = pd.Series(art["scaler_std"])[num_cols]
        num = _log_numeric(df, num_cols, log_cols)

    cat = vocab.transform(df)
    X = pd.concat([(num - mean) / std, cat], axis=1)
    assert not X.isna().any().any(), "NaNs in home features"
    X_np = X.to_numpy(dtype="float32")

    if refit:
        art["feature_columns"] = list(X.columns)
        (out / "artifacts.json").write_text(json.dumps(art, indent=2))
        np.save(out / "X_train_normal.npy", X_np)
    else:
        np.save(out / f"X_{name}.npy", X_np)

    meta_cols = [c for c in ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"] if c in raw]
    meta = raw[meta_cols].copy() if meta_cols else pd.DataFrame(index=raw.index)
    meta.to_csv(out / f"meta_{name}.csv", index=False)

    unknown_rate = {c: float(cat[f"{c}_{Unknown}"].mean()) for c in vocab.cols}
    print(f"{'refit' if refit else 'plan 1'}: {X_np.shape[0]} connections, {X_np.shape[1]} features")
    print("share of rows falling into 'unknown' per column:", {k: round(v, 3) for k, v in unknown_rate.items()})
    print("(a high share for state/service means the Zeek mapping needs work)")
    print(f"saved to {out.resolve()}")

#CLI
#Define the command-line interface for running USNW-NB15 preprocessing
#Required path to training CSV file
#Required path to test CSV file
#Directory so processed arrays and metadata will be saved
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("unsw", help="preprocess UNSW-NB15 train/test CSVs")
    u.add_argument("--train", required=True, help="path to the training CSV")
    u.add_argument("--test", required=True, help="path to the test CSV")
    u.add_argument("--out_dir", default="processed_unsw")
    u.add_argument("--min_freq", type=int, default=5,
                   help="categories rarer than this in normal train rows collapse to unknown")

    h = sub.add_parser("home", help="preprocess a home Zeek conn.log")
    h.add_argument("--conn_log", required=True, help="Zeek conn.log (TSV or JSON lines)")
    h.add_argument("--out_dir", default="processed_home")
    h.add_argument("--artifacts_dir", default="processed_unsw",
                   help="folder with vocab.json + artifacts.json to transform with (ignored with --refit)")
    h.add_argument("--refit", action="store_true",
                   help="Plan 2: fit vocab/scaler on this file (normal days only)")
    h.add_argument("--name", default="home", help="output name suffix for X_<name>.npy / meta_<name>.csv")
    h.add_argument("--min_freq", type=int, default=1, help="min category count when --refit")

    args = ap.parse_args()
    if args.cmd == "unsw":
        preprocess_unsw(args.train, args.test, args.out_dir, args.min_freq)
    else:
        preprocess_home(args.conn_log, args.out_dir, args.artifacts_dir, args.refit, args.name, args.min_freq)
