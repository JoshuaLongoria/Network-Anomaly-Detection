"""
vae_home.py — VAE anomaly detector for the HOME data, for a fair comparison
with gan.py on the same conn_features.csv / dns_features.csv.

Same idea as the GAN: train only on normal traffic. Score each row by its
negative ELBO (a lower bound on -log p(x)); higher = more suspicious. Unlike
the discriminator, the ELBO is a real density estimate, so it should be
steadier and should do better where attacks blend into normal traffic.

Uses the SAME preprocessing and train/test split as gan.py (imported from it),
so GAN vs VAE on home data is apples-to-apples.

Run:
    python src/vae_home.py --dataset conn
    python src/vae_home.py --dataset dns
"""

import argparse
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from gan import FEATURES, split_csv      # identical feature sets + split as the GAN


# ----------------------------------------------------------------------
# Same preprocessing as gan.py, but also returns the categorical group sizes
# (the VAE needs them to score numeric vs categorical columns differently).
# ----------------------------------------------------------------------
def preprocess_home(csv_path, numeric, categorical):
    df = pd.read_csv(csv_path, low_memory=False)
    label = df["label"].to_numpy()
    attack = df["attack"].fillna("").to_numpy()

    num = np.log1p(df[numeric].clip(lower=0).to_numpy(dtype=float))
    normal = label == 0
    mean = num[normal].mean(axis=0)
    std = num[normal].std(axis=0) + 1e-8
    num = (num - mean) / std

    cat_arrays, cat_sizes = [], []
    for c in categorical:
        d = pd.get_dummies(df[c].astype(str))
        cat_arrays.append(d.to_numpy(dtype=float))
        cat_sizes.append(d.shape[1])

    X = (np.hstack([num] + cat_arrays) if cat_arrays else num).astype(np.float32)
    print(f"{csv_path}: {X.shape[0]:,} rows, {X.shape[1]} features "
          f"({len(numeric)} numeric + {sum(cat_sizes)} one-hot)")
    return X, label, attack, len(numeric), cat_sizes


# ----------------------------------------------------------------------
# VAE (same shape as the teammate's: enc 128->64, latent 8, Gaussian numeric
# outputs + categorical cross-entropy, Gaussian latent)
# ----------------------------------------------------------------------
class VAE(nn.Module):
    def __init__(self, n_num, cat_sizes, latent=8, hidden=(128, 64)):
        super().__init__()
        self.n_num = n_num
        self.cat_sizes = list(cat_sizes)
        d = n_num + sum(self.cat_sizes)
        h1, h2 = hidden
        self.enc = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.fc_mu = nn.Linear(h2, latent)
        self.fc_logvar = nn.Linear(h2, latent)
        self.dec = nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU())
        self.out_num = nn.Linear(h1, n_num)
        self.out_cat = nn.Linear(h1, sum(self.cat_sizes))

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def decode(self, z):
        h = self.dec(z)
        return self.out_num(h), self.out_cat(h)

    def recon_nll(self, x, mu_x, logits):
        # numeric: Gaussian NLL with sigma = 1
        z = x[:, :self.n_num] - mu_x
        num = (0.5 * z ** 2 + 0.5 * math.log(2 * math.pi)).sum(1)
        # categorical: cross-entropy per one-hot group
        cat = x.new_zeros(len(x))
        xs = ls = self.n_num
        lo = 0
        for k in self.cat_sizes:
            target = x[:, xs:xs + k].argmax(1)
            cat = cat + F.cross_entropy(logits[:, lo:lo + k], target, reduction="none")
            xs += k; lo += k
        return num + cat

    @staticmethod
    def kl(mu, logvar):
        return -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        mu_x, logits = self.decode(z)
        return self.recon_nll(x, mu_x, logits), self.kl(mu, logvar)

    @torch.no_grad()
    def score(self, X, K=10, batch_size=4096):
        """Negative ELBO per row, averaged over K latent samples. Higher = anomalous."""
        self.eval()
        out = []
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size]
            mu, logvar = self.encode(xb)
            std = torch.exp(0.5 * logvar)
            nll = torch.stack([self.recon_nll(xb, *self.decode(mu + torch.randn_like(mu) * std))
                               for _ in range(K)]).mean(0)
            out.append(nll + self.kl(mu, logvar))
        return torch.cat(out).cpu().numpy()


# ----------------------------------------------------------------------
def train(model, X_train, X_test, y_test, epochs, batch_size, lr, warmup, K):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train), batch_size=batch_size, shuffle=True)
    history = []
    for epoch in range(1, epochs + 1):
        beta = min(1.0, epoch / warmup) if warmup > 0 else 1.0   # KL warm-up
        model.train()
        for (xb,) in loader:
            nll, kl = model(xb)
            loss = (nll + beta * kl).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        s = model.score(X_test, K=K)
        auroc = roc_auc_score(y_test, s)
        auprc = average_precision_score(y_test, s)
        history.append({"epoch": epoch, "auroc": auroc, "auprc": auprc})
        print(f"[{epoch:3d}] AUROC {auroc:.3f}  AUPRC {auprc:.3f}")
    return pd.DataFrame(history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(FEATURES), default="conn")
    ap.add_argument("--data", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    numeric, categorical = FEATURES[args.dataset]
    data = args.data or f"data/home/{args.dataset}_features.csv"
    tag = args.tag or args.dataset

    X, label, attack, n_num, cat_sizes = preprocess_home(data, numeric, categorical)
    X_train, X_test, y_test, a_test = split_csv(X, label, attack, args.seed)

    model = VAE(n_num, cat_sizes, args.latent)
    history = train(model, X_train, X_test, y_test, args.epochs,
                    args.batch_size, args.lr, args.warmup, args.K)

    s = model.score(X_test, K=args.K)
    pd.DataFrame({"label": y_test, "attack": a_test, "score": s}).to_csv(
        f"results/vae_{tag}_scores.csv", index=False)
    history.to_csv(f"results/vae_{tag}_history.csv", index=False)
    torch.save(model.state_dict(), f"results/vae_{tag}.pt")
    print(f"\nSaved results/vae_{tag}_scores.csv, results/vae_{tag}_history.csv, vae_{tag}.pt")


if __name__ == "__main__":
    main()
