"""Variational autoencoder model and training scaffold.

Train only on normal traffic. A useful anomaly score can be based on negative
evidence lower bound (negative ELBO) evaluated on held-out examples.
"""
import argparse
import json
import math
from pathlib import Path
from xml.parsers.expat import model

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score

Category_Cols = ["proto", "service", "state"]
# Features Zeek can also provide (Plan 1: shared subset)
Shared_Numeric = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]

# Approximate Zeek conn_state -> UNSW-NB15 (Argus) state mapping, for Plan 1.
# The two tools define states differently, so this is a best-effort mapping.
# Check it against the state values actually present in artifacts.json.
ZEEK_TO_UNSW_STATE = {
    "S0": "REQ",     # attempt seen, no reply
    "S1": "CON",     # established, not closed
    "S2": "CON",
    "S3": "CON",
    "SF": "FIN",     # normal establishment and termination
    "REJ": "RST",    # rejected
    "RSTO": "RST",
    "RSTR": "RST",
    "RSTOS0": "RST",
    "RSTRH": "RST",
    "SH": "REQ",
    "SHR": "REQ",
    "OTH": "INT",    # no SYN seen / mid-stream
}

#Convert Zeek conn_state to the closest UNSW-NB15 state (unknown -> INT)
def map_zeek_state(state: str) -> str:
    return ZEEK_TO_UNSW_STATE.get(state, "INT")

#Load preprocessed arrays and arrange their colums for VAE input
def load_data(data_dir: str, features: str = "all", clip: float = 10.0) -> dict:
    d = Path(data_dir)
    art = json.loads((d / "artifacts.json").read_text())
    cols, num_set = art["feature_columns"], set(art["numeric_columns"])

    num_names = [c for c in art["numeric_columns"] if features == "all" or c in Shared_Numeric]
    groups = [[c for c in cols if c not in num_set and c.startswith(col + "_")] for col in Category_Cols]
    order = num_names + [c for g in groups for c in g]
    idx = [cols.index(c) for c in order]
    n_num = len(num_names)

#Load a single array and reorder it to match selected model inputs
    def get(name):
        X = np.load(d / name).astype("float32")[:, idx]
        if clip:  # tame extreme outliers (scaled values can reach ~35 sigma)
            X[:, :n_num] = np.clip(X[:, :n_num], -clip, clip)
        return X

    cat_path = d / "attack_cat_test.npy"
    return {
        "X_train_normal": get("X_train_normal.npy"),
        "X_test": get("X_test.npy"),
        "y_test": np.load(d / "y_test.npy"),
        "cat_test": np.load(cat_path, allow_pickle=True).astype(str) if cat_path.exists() else None,
        "n_num": n_num,
        "cat_sizes": [len(g) for g in groups],
        "feature_names": order,
    }

#Variational Autoencoder: numeric + categorical inputs, Gaussian latent, Gaussian numeric outputs, categorical logits outputs
class VAE(nn.Module):
    def __init__(self, n_num: int, cat_sizes, latent: int = 8, hidden=(128, 64), learn_sigma: bool = False):
        super().__init__()
        self.n_num, self.cat_sizes = n_num, list(cat_sizes)
        d = n_num + sum(self.cat_sizes)
        h1, h2 = hidden
        self.enc = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.fc_mu = nn.Linear(h2, latent)
        self.fc_logvar = nn.Linear(h2, latent)
        self.dec = nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU())
        self.out_num = nn.Linear(h1, n_num)
        self.out_cat = nn.Linear(h1, sum(self.cat_sizes))
        # Gaussian std for numeric columns: fixed at 1 unless learn_sigma
        self.log_sigma = nn.Parameter(torch.zeros(n_num), requires_grad=learn_sigma)

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    def decode(self, z):
        h = self.dec(z)
        return self.out_num(h), self.out_cat(h)

#Calculate reconstruction losses seperately for numeric and categorical features, per row. Numeric = Gaussian NLL, Categorical = cross-entropy.
    def recon_terms(self, x, mu_x, logits):
        log_sigma = self.log_sigma.clamp(-3.0, 3.0)
        z = (x[:, : self.n_num] - mu_x) / log_sigma.exp()
        num = 0.5 * z ** 2 + log_sigma + 0.5 * math.log(2 * math.pi)
        cats = []
        xs, ls = self.n_num, 0
        for k in self.cat_sizes:
            target = x[:, xs: xs + k].argmax(1)
            cats.append(F.cross_entropy(logits[:, ls: ls + k], target, reduction="none"))
            xs, ls = xs + k, ls + k
        cat = torch.stack(cats, 1) if cats else x.new_zeros(len(x), 0)
        return num, cat
#Combine numeric and categorical reconstruction losses into a single per-row NLL.
    def recon_nll(self, x, mu_x, logits):
        num, cat = self.recon_terms(x, mu_x, logits)
        return num.sum(1) + cat.sum(1)

    @staticmethod
    def kl(mu, logvar):
        return -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)
#Run a complete VAE pass: encode, sample latent, decode, return per-row reconstruction NLL and KL divergence.
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        mu_x, logits = self.decode(z)
        return self.recon_nll(x, mu_x, logits), self.kl(mu, logvar)

#Calculate anamoly scares using repeated latent samples for each row; Higher = -ELBO means more unsual activity
@torch.no_grad()
def score_samples(model, X, K: int = 10, batch_size: int = 4096, device="cpu",
                  deterministic: bool = False) -> dict:
    model.eval()
    out = {"neg_elbo": [], "recon": [], "kl": []}
    with torch.random.fork_rng(devices=[]) if deterministic else _nullcontext():
        if deterministic:
            torch.manual_seed(12345)
        for i in range(0, len(X), batch_size):
            xb = X[i: i + batch_size].to(device)
            mu, logvar = model.encode(xb)
            std = torch.exp(0.5 * logvar)
            nll = torch.stack([model.recon_nll(xb, *model.decode(mu + torch.randn_like(mu) * std))
                               for _ in range(K)]).mean(0)
            kl = model.kl(mu, logvar)
            out["neg_elbo"].append(nll + kl)
            out["recon"].append(nll)
            out["kl"].append(kl)
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}

#Minimial context manager used when deterministic scoring is not needed (torch.random.fork_rng is only available in PyTorch >= 2.0)
class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

#Estimate the average reconstruction loss attributable to each input feature or category group
@torch.no_grad()
def feature_contributions(model, X, feature_names, device="cpu", batch_size: int = 4096) -> dict:
    model.eval()
    nums, cats = [], []
    for i in range(0, len(X), batch_size):
        xb = X[i: i + batch_size].to(device)
        mu, _ = model.encode(xb)
        n, c = model.recon_terms(xb, *model.decode(mu))
        nums.append(n.cpu())
        cats.append(c.cpu())
    num = torch.cat(nums).mean(0).numpy()
    cat = torch.cat(cats).mean(0).numpy()
    out = {feature_names[j]: float(num[j]) for j in range(model.n_num)}
    for name, v in zip(Category_Cols, cat):
        out[name + "_group"] = float(v)
    return out

#Train on normal recors and use held-out normal records for early stopping. KL warm-up is optional.
def train_vae(model, X_tr, X_val, epochs, batch_size, lr, warmup, patience, K_val, device):
    loader = DataLoader(TensorDataset(X_tr), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(epochs):
        beta = min(1.0, (ep + 1) / warmup) if warmup > 0 else 1.0   # KL warm-up
        model.train()
        for (xb,) in loader:
            nll, kl = model(xb.to(device))
            loss = (nll + beta * kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(score_samples(model, X_val, K=K_val, device=device,
                                  deterministic=True)["neg_elbo"].mean())
        history.append(val)
        if ep + 1 >= warmup:  # only compare once the full ELBO (beta = 1) is being optimized
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


#Evaluate anamonly scores using a threshold based on held-out normal records
def evaluate(score, y, cats, val_scores, pct: float = 95.0) -> dict:
    thr = float(np.percentile(val_scores, pct))
    pred = score > thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    tpr, fpr = float(pred[y == 1].mean()), float(pred[y == 0].mean())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    res = {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "threshold": thr, "fpr": fpr, "val_fpr": float((val_scores > thr).mean()),
        "tpr": tpr, "precision": prec,
        "f1": 2 * prec * tpr / (prec + tpr) if (prec + tpr) else 0.0,
        "per_attack": {},
    }
    if cats is not None:  #If attack categories exist, calculate detected results for each attack type
        normal_scores = score[y == 0]
        for c in sorted(set(cats[y == 1])):
            m = (cats == c) & (y == 1)
            lab = np.r_[np.zeros(len(normal_scores)), np.ones(int(m.sum()))]
            res["per_attack"][c] = {
                "n": int(m.sum()),
                "detect_rate": float(pred[m].mean()),
                "auroc": float(roc_auc_score(lab, np.r_[normal_scores, score[m]])),
            }
    return res

#Combine results from multiple random seeps runs using mean and standard deviation for each metric
def summarize(runs: list) -> dict:
    ms = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v))}
    out = {k: ms([r[k] for r in runs]) for k in ["auroc", "auprc", "fpr", "val_fpr", "tpr", "precision", "f1"]}
    out["per_attack"] = {
        c: {m: ms([r["per_attack"][c][m] for r in runs]) for m in ["detect_rate", "auroc"]}
        for c in runs[0]["per_attack"]
    }
    return out

#Define settings that can be supllied when running the script from the command line 
# Train and evaluate a VAE on the UNSW-NB15 dataset, saving results to disk.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="processed_unsw")
    ap.add_argument("--out_dir", default="results_vae")
    ap.add_argument("--features", choices=["all", "shared"], default="all",
                    help="shared = dur, packets, bytes + proto/service/state (Zeek-compatible)")
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=10, help="epochs of KL warm-up (0 = off)")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--val_frac", type=float, default=0.1, help="fraction of normal train held out")
    ap.add_argument("--K", type=int, default=10, help="latent samples per row when scoring")
    ap.add_argument("--clip", type=float, default=10.0, help="clip scaled numerics to +/-clip (0 = off)")
    ap.add_argument("--pct", type=float, default=95.0, help="threshold percentile of held-out normal")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--learn_sigma", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    # Make sure early stopping can always select a best checkpoint
    #Prevent warmup from exceeding beyond traning, checkpiont selection will not work if warmup is longer than training
    if args.warmup > args.epochs:
        print(f"warning: warmup ({args.warmup}) > epochs ({args.epochs}); setting warmup = epochs")
        args.warmup = args.epochs

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data_dir, args.features, args.clip)
    Xn, Xte = data["X_train_normal"], torch.from_numpy(data["X_test"])
    y, cats = data["y_test"], data["cat_test"]
    print(f"features={args.features}: {Xn.shape[1]} inputs ({data['n_num']} numeric, "
          f"cat sizes {data['cat_sizes']}); normal train rows {len(Xn)}; test rows {len(Xte)}")

    runs = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(Xn))
        n_val = int(len(Xn) * args.val_frac)
        X_val = torch.from_numpy(Xn[perm[:n_val]])
        X_tr = torch.from_numpy(Xn[perm[n_val:]])

        model = VAE(data["n_num"], data["cat_sizes"], args.latent, learn_sigma=args.learn_sigma).to(args.device)
        hist = train_vae(model, X_tr, X_val, args.epochs, args.batch_size, args.lr,
                         args.warmup, args.patience, K_val=5, device=args.device)

        s_val = score_samples(model, X_val, args.K, device=args.device)
        s_te = score_samples(model, Xte, args.K, device=args.device)
        res = evaluate(s_te["neg_elbo"], y, cats, s_val["neg_elbo"], args.pct)
        res["seed"], res["epochs_run"] = seed, len(hist)

        # Which inputs drive the score: mean per-feature NLL, normal vs attack test rows
        Xte_np = data["X_test"]
        res["feature_contrib"] = {
            "normal": feature_contributions(model, torch.from_numpy(Xte_np[y == 0]),
                                            data["feature_names"], args.device),
            "attack": feature_contributions(model, torch.from_numpy(Xte_np[y == 1]),
                                            data["feature_names"], args.device),
        }
        runs.append(res)
        print(f"seed {seed}: AUROC {res['auroc']:.4f}  AUPRC {res['auprc']:.4f}  "
              f"test FPR {res['fpr']:.3f} (val FPR {res['val_fpr']:.3f})  TPR {res['tpr']:.3f}  "
              f"({len(hist)} epochs)")
#Save labels, anomaly scores, loss components, and validation history for each seed, along with the trained model and its parameters
        np.savez(out / f"scores_vae_seed{seed}.npz", y=y, test_neg_elbo=s_te["neg_elbo"],
                 test_recon=s_te["recon"], test_kl=s_te["kl"], val_neg_elbo=s_val["neg_elbo"],
                 val_history=np.array(hist))
        torch.save({"state_dict": model.state_dict(), "n_num": data["n_num"],
                    "cat_sizes": data["cat_sizes"], "latent": args.latent,
                    "learn_sigma": args.learn_sigma, "threshold": res["threshold"],
                    "feature_names": data["feature_names"], "clip": args.clip},
                   out / f"vae_seed{seed}.pt")
#Calculate mean and standard deviation for each metric across all seeds, and save a summary JSON file with the results
    summ = summarize(runs)
    (out / "results_vae.json").write_text(json.dumps({"args": vars(args), "runs": runs, "summary": summ}, indent=2))

    print(f"\n=== VAE ({args.seeds} seeds, mean +/- std) ===")
    for k in ["auroc", "auprc", "fpr", "val_fpr", "tpr", "precision", "f1"]:
        print(f"{k:>10}: {summ[k]['mean']:.4f} +/- {summ[k]['std']:.4f}")
    if summ["per_attack"]:
        print("\nper-attack (detection rate at threshold | AUROC vs normal):")
        for c, v in summ["per_attack"].items():
            print(f"  {c:<15} {v['detect_rate']['mean']:.3f} +/- {v['detect_rate']['std']:.3f} | "
                  f"{v['auroc']['mean']:.3f}")
    print(f"\nsaved to {out.resolve()}")

#Experiment run only when this script is executed directly, not when imported as a module
if __name__ == "__main__":
    main()
