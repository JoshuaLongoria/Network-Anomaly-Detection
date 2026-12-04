"""
gan.py — GAN anomaly detector for the network project.

Idea (same as the VAE side): train ONLY on normal traffic. The generator
learns to make fake "normal" rows; the discriminator learns to tell real
normal from fake. At test time, score each row by how UN-real it looks:

    anomaly score = 1 - D(x)          (higher = more suspicious)

Train on label==0 rows only. Test on held-out normal + all attacks.

Run:
    python src/gan.py --dataset conn      # conn_features.csv (scan/ssh/exfil)
    python src/gan.py --dataset dns       # dns_features.csv  (dga/beacon/tunnel)

For UNSW-NB15, add an entry to FEATURES below with its column names and pass
--data pointing at the UNSW csv.
"""

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score

# ----------------------------------------------------------------------
# Which columns are features, per dataset: (numeric, categorical)
# ----------------------------------------------------------------------
FEATURES = {
    "conn": (["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"],
             ["proto", "service", "conn_state"]),
    "dns":  (["n_queries", "n_unique_domains", "frac_nxdomain",
              "frac_txt", "avg_qlen", "avg_entropy"],
             []),
    # "unsw": (["dur", "sbytes", "dbytes", "spkts", "dpkts"],
    #          ["proto", "service", "state"]),
}

NOISE_DIM = 16


# ----------------------------------------------------------------------
# Preprocessing  (the VAE must use these exact steps too)
# ----------------------------------------------------------------------
def preprocess(csv_path, numeric, categorical):
    df = pd.read_csv(csv_path, low_memory=False)
    label = df["label"].to_numpy()
    attack = df["attack"].fillna("").to_numpy()

    # log(1+x) tames the heavy-tailed numbers (a few huge values dominate otherwise)
    num = np.log1p(df[numeric].clip(lower=0).to_numpy(dtype=float))

    # standardize numerics using NORMAL rows only (don't leak attack stats)
    normal = label == 0
    mean = num[normal].mean(axis=0)
    std = num[normal].std(axis=0) + 1e-8
    num = (num - mean) / std

    # one-hot the categories (none for the DNS dataset)
    if categorical:
        cat = pd.get_dummies(df[categorical].astype(str), prefix=categorical)
        n_cat = cat.shape[1]
        cat = cat.to_numpy(dtype=float)
        X = np.hstack([num, cat]).astype(np.float32)
    else:
        n_cat = 0
        X = num.astype(np.float32)

    print(f"{csv_path}: {X.shape[0]:,} rows, {X.shape[1]} features "
          f"({len(numeric)} numeric + {n_cat} one-hot)")
    return X, label, attack


def split(X, label, attack, seed):
    """Normal -> 80% train / 20% held-out. Test = held-out normal + all attacks."""
    rng = np.random.default_rng(seed)
    normal_idx = np.where(label == 0)[0]
    attack_idx = np.where(label == 1)[0]
    rng.shuffle(normal_idx)

    cut = int(0.8 * len(normal_idx))
    train_idx = normal_idx[:cut]
    test_idx = np.concatenate([normal_idx[cut:], attack_idx])

    X_train = torch.tensor(X[train_idx])
    X_test = torch.tensor(X[test_idx])
    y_test = label[test_idx]
    a_test = attack[test_idx]

    print(f"train: {len(train_idx):,} normal | "
          f"test: {len(test_idx):,} ({int(y_test.sum()):,} attack)")
    return X_train, X_test, y_test, a_test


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

    history = []   # AUROC/AUPRC per epoch -> the "discriminator drift" plot
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        for (real,) in loader:
            real = real.to(device)
            n = real.size(0)

            # --- discriminator: real normal -> 1, fake -> 0 ---
            for _ in range(d_steps):
                z = torch.randn(n, NOISE_DIM, device=device)
                fake = G(z).detach()
                d_real, d_fake = D(real), D(fake)
                d_loss = -torch.mean(torch.log(d_real + 1e-8) +
                                     torch.log(1 - d_fake + 1e-8))
                d_opt.zero_grad(); d_loss.backward(); d_opt.step()

            # --- generator: wants D(fake) -> 1 ---
            z = torch.randn(n, NOISE_DIM, device=device)
            g_fake = D(G(z))
            g_loss = -torch.mean(torch.log(g_fake + 1e-8))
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
    score = 1 - dx                      # higher = more anomalous
    auroc = roc_auc_score(y_test, score)
    auprc = average_precision_score(y_test, score)
    return auroc, auprc, float(dx.mean())


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(FEATURES), default="conn")
    ap.add_argument("--data", default=None,
                    help="feature CSV (defaults to data/home/<dataset>_features.csv)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--d_steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    numeric, categorical = FEATURES[args.dataset]
    data = args.data or f"data/home/{args.dataset}_features.csv"
    scores_out = f"results/gan_{args.dataset}_scores.csv"
    history_out = f"results/gan_{args.dataset}_history.csv"
    model_out = f"results/gan_{args.dataset}_discriminator.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, label, attack = preprocess(data, numeric, categorical)
    X_train, X_test, y_test, a_test = split(X, label, attack, args.seed)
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