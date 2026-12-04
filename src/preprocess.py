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
Unkown = "unknown"
Unknown_Idx = 0
Skew_Threshold = 1.0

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
            self.stoi[col] = {Unkown: Unknown_Idx, **{v: i + 1 for i, v in enumerate(kept)}}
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


def preprocess_home() -> None:
    """Load, transform, and save home-network train/test features."""
    raise NotImplementedError("Home-network preprocessing is not implemented yet.")


#CLI
#Define the command-line interface for running USNW-NB15 preprocessing
#Required path to training CSV file
#Required path to test CSV file
#Directory so processed arrays and metadata will be saved
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out_dir", default="processed_unsw")
    ap.add_argument("--min_freq", type=int, default=5,
                    help="categories rarer than this in train collapse to unknown")
    #Parse the value supplied by user in the terminal
    args = ap.parse_args()
    #Run the preprocessing with the paths and options supplied by the user on command line
    preprocess_unsw(args.train, args.test, args.out_dir, args.min_freq)
