"""
gan.py — GAN anomaly detector for the network project.

Idea (same as the VAE side): train ONLY on normal traffic. The generator
learns to make fake "normal" rows; the discriminator learns to tell real
normal from fake. At test time, score each row by how UN-real it looks:

    anomaly score = 1 - D(x)          (higher = more suspicious)

Train on normal only. Test on held-out normal + all attacks.

Two input formats:
  CSV  (home data) — Joshua's features_home.py output, preprocessed inline here:
      python src/gan.py --dataset conn
      python src/gan.py --dataset dns
  NPY  (UNSW) — Angelique's preprocess.py output, already model-ready,
      so the GAN and VAE read the identical arrays:
      python src/gan.py --format npy --data_dir processed_unsw --features all
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score

# ----------------------------------------------------------------------
# CSV feature sets (home data), per dataset: (numeric, categorical)
# ----------------------------------------------------------------------
FEATURES = {
    "conn": (["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"],
             ["proto", "service", "conn_state"]),
    "dns":  (["n_queries", "n_unique_domains", "frac_nxdomain",
              "frac_txt", "avg_qlen", "avg_entropy"],
             []),
}

# UNSW column groups (match preprocess.py / vae.py exactly)
UNSW_CAT = ["proto", "service", "state"]
UNSW_SHARED_NUMERIC = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]

NOISE_DIM = 16


# ----------------------------------------------------------------------
# CSV preprocessing (home data; the VAE must use these exact steps too)
# ----------------------------------------------------------------------
def preprocess_csv(csv_path, numeric, categorical):
    df = pd.read_csv(csv_path, low_memory=False)
    label = df["label"].to_numpy()
    attack = df["attack"].fillna("").to_numpy()

    num = np.log1p(df[numeric].clip(lower=0).to_numpy(dtype=float))
    normal = label == 0
    mean = num[normal].mean(axis=0)
    std = num[normal].std(axis=0) + 1e-8
    num = (num - mean) / std

    if categorical:
        cat = pd.get_dummies(df[categorical].astype(str), prefix=categorical)
        n_cat = cat.shape[1]
        X = np.hstack([num, cat.to_numpy(dtype=float)]).astype(np.float32)
    else:
        n_cat = 0
        X = num.astype(np.float32)

    print(f"{csv_path}: {X.shape[0]:,} rows, {X.shape[1]} features "
          f"({len(numeric)} numeric + {n_cat} one-hot)")
    return X, label, attack


def split_csv(X, label, attack, seed):
    """Normal -> 80% train / 20% held-out. Test = held-out normal + all attacks."""
    rng = np.random.default_rng(seed)
    normal_idx = np.where(label == 0)[0]
    attack_idx = np.where(label == 1)[0]
    rng.shuffle(normal_idx)
    cut = int(0.8 * len(normal_idx))
    train_idx, test_idx = normal_idx[:cut], np.concatenate([normal_idx[cut:], attack_idx])

    X_train = torch.tensor(X[train_idx])
    X_test = torch.tensor(X[test_idx])
    y_test = label[test_idx]
    a_test = attack[test_idx]
    print(f"train: {len(train_idx):,} normal | "
          f"test: {len(test_idx):,} ({int(y_test.sum()):,} attack)")
    return X_train, X_test, y_test, a_test


# ----------------------------------------------------------------------
# NPY loading (UNSW; teammate's preprocess.py output — already model-ready)
# ----------------------------------------------------------------------
def load_npy(data_dir, features="all", clip=10.0):
    d = Path(data_dir)
    art = json.loads((d / "artifacts.json").read_text())
    cols = art["feature_columns"]
    num_set = set(art["numeric_columns"])

    num_names = [c for c in art["numeric_columns"]
                 if features == "all" or c in UNSW_SHARED_NUMERIC]
    groups = [[c for c in cols if c not in num_set and c.startswith(col + "_")]
              for col in UNSW_CAT]
    order = num_names + [c for g in groups for c in g]
    idx = [cols.index(c) for c in order]
    n_num = len(num_names)

    def get(name):
        X = np.load(d / name).astype("float32")[:, idx]
        if clip:                              # tame extreme scaled values (match vae.py)
            X[:, :n_num] = np.clip(X[:, :n_num], -clip, clip)
        return X

    X_train = get("X_train_normal.npy")       # already the normal training rows
    X_test = get("X_test.npy")
    y_test = np.load(d / "y_test.npy")
    cat_path = d / "attack_cat_test.npy"
    attack = (np.load(cat_path, allow_pickle=True).astype(str)
              if cat_path.exists() else np.array([""] * len(y_test)))
    attack = np.where(y_test == 1, attack, "")   # blank attack name on normal rows

    print(f"{data_dir}: train {X_train.shape[0]:,} normal, "
          f"test {X_test.shape[0]:,} ({int((y_test == 1).sum()):,} attack), "
          f"{X_train.shape[1]} features ({n_num} numeric)")
    return (torch.tensor(X_train), torch.tensor(X_test),
            y_test.astype(int), attack)


# ----------------------------------------------------------------------
# Models (small fully connected nets, like the 2D GAN homework)
# ----------------------------------------------------------------------
class Generator(nn.Module):
    def __init__(self, data_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NOISE_DIM, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, data_dim),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, data_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, 128), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train(X_train, X_test, y_test, device, epochs, batch_size, d_steps, seed):
    torch.manual_seed(seed)
    data_dim = X_train.shape[1]
    G = Generator(data_dim).to(device)
    D = Discriminator(data_dim).to(device)
    g_opt = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    d_opt = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train),
        batch_size=batch_size, shuffle=True, drop_last=True)

    history = []
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        for (real,) in loader:
            real = real.to(device)
            n = real.size(0)
            for _ in range(d_steps):
                z = torch.randn(n, NOISE_DIM, device=device)
                fake = G(z).detach()
                d_real, d_fake = D(real), D(fake)
                d_loss = -torch.mean(torch.log(d_real + 1e-8) +
                                     torch.log(1 - d_fake + 1e-8))
                d_opt.zero_grad(); d_loss.backward(); d_opt.step()
            z = torch.randn(n, NOISE_DIM, device=device)
            g_loss = -torch.mean(torch.log(D(G(z)) + 1e-8))
            g_opt.zero_grad(); g_loss.backward(); g_opt.step()

        auroc, auprc, dx = evaluate(D, X_test, y_test, device)
        history.append({"epoch": epoch, "auroc": auroc, "auprc": auprc,
                        "D(x)": dx, "d_loss": d_loss.item()})
        print(f"[{epoch:3d}] d_loss {d_loss.item():.3f}  D(x) {dx:.2f}  "
              f"AUROC {auroc:.3f}  AUPRC {auprc:.3f}")
    return G, D, pd.DataFrame(history)


def evaluate(D, X_test, y_test, device):
    D.eval()
    with torch.no_grad():
        dx = D(X_test.to(device)).cpu().numpy().ravel()
    score = 1 - dx
    return (roc_auc_score(y_test, score),
            average_precision_score(y_test, score), float(dx.mean()))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["csv", "npy"], default="csv")
    # CSV (home) options
    ap.add_argument("--dataset", choices=list(FEATURES), default="conn")
    ap.add_argument("--data", default=None,
                    help="CSV path (defaults to data/home/<dataset>_features.csv)")
    # NPY (UNSW) options
    ap.add_argument("--data_dir", default="processed_unsw")
    ap.add_argument("--features", choices=["all", "shared"], default="all")
    ap.add_argument("--clip", type=float, default=10.0)
    # shared options
    ap.add_argument("--tag", default=None, help="output name tag (default: dataset / 'unsw')")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--d_steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.format == "npy":
        X_train, X_test, y_test, a_test = load_npy(args.data_dir, args.features, args.clip)
        tag = args.tag or "unsw"
    else:
        numeric, categorical = FEATURES[args.dataset]
        data = args.data or f"data/home/{args.dataset}_features.csv"
        X, label, attack = preprocess_csv(data, numeric, categorical)
        X_train, X_test, y_test, a_test = split_csv(X, label, attack, args.seed)
        tag = args.tag or args.dataset

    scores_out = f"results/gan_{tag}_scores.csv"
    history_out = f"results/gan_{tag}_history.csv"
    model_out = f"results/gan_{tag}_discriminator.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G, D, history = train(X_train, X_test, y_test, device,
                          args.epochs, args.batch_size, args.d_steps, args.seed)

    history.to_csv(history_out, index=False)
    D.eval()
    with torch.no_grad():
        dx = D(X_test.to(device)).cpu().numpy().ravel()
    pd.DataFrame({"label": y_test, "attack": a_test,
                  "score": 1 - dx}).to_csv(scores_out, index=False)
    torch.save(D.state_dict(), model_out)
    print(f"\nSaved {scores_out}, {history_out}, {model_out}")


if __name__ == "__main__":
    main()
