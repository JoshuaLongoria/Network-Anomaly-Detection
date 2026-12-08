# Network Anomaly Detection: VAE vs. GAN

**CS 4331 Generative AI, Texas Tech University, Fall 2026**
- Josh Longoria · Angelique Gonzalez · Instructor: Dr. Stas Tiomkin

We train a **Variational Autoencoder (VAE)** and a **Generative Adversarial Network (GAN)** only on *normal* network traffic, then compare how well each flags attacks treated as out-of-distribution behavior:

- **VAE score:** negative ELBO (a low ELBO means the model finds the traffic unlikely)
- **GAN score:** 1 − D(x) (a low discriminator "realness" score means suspicious)

Higher score = more suspicious, for both. We test on two datasets:

1. **Part A: UNSW-NB15**, a labeled benchmark with 9 attack types (main experiment)
2. **Part B: our own home network**, logged with Zeek and Pi-hole on a Raspberry Pi 5, with six attacks we simulate ourselves (real-world extension)

Attacks are **never used for training**. They appear only in the test data.

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── data/                     # NOT committed (private traffic + large files)
│   ├── unsw/                 # UNSW-NB15 CSVs + processed_unsw/ (.npy arrays)
│   └── home/                 # Zeek logs, pihole.db, *_all.csv, *_features.csv
├── src/
│   ├── preprocess.py         # UNSW + home preprocessing -> .npy (Angelique)
│   ├── vae.py                # VAE for UNSW (.npy format)   (Angelique)
│   ├── vae_home.py           # VAE for home CSVs            (Josh)
│   ├── gan.py                # GAN; reads home CSV or UNSW .npy (Josh)
│   ├── load_logs.py          # combine Zeek conn/dns logs -> conn_all.csv / dns_all.csv (Josh)
│   ├── features_home.py      # home logs -> labeled feature rows (Josh)
│   ├── plotting.py           # drift, score hist, ROC/PR, per-attack charts (Josh)
│   └── alert.py              # score new Zeek logs and flag anomalies (Josh)
├── attacks/
│   ├── attack_log.csv        # date, attack, attacker IP, target IP, start, end, command
│   ├── dga_lookups.py        # random-domain DNS lookups
│   ├── beacon.py             # same odd domain every 60 s
│   └── dns_tunnel.py         # long random TXT subdomain lookups
├── results/                  # committed figures, score CSVs, and trained models
│   ├── Home_GAN_Results/
│   ├── Home_VAE_Results/
│   ├── UNSW_GAN_Results/
│   └── UNSW_VAE_Results/
└── report/                   # final report + slides
```

---

## Setup

Python 3.11+.

```bash
pip install -r requirements.txt   # torch, pandas, numpy, scikit-learn, matplotlib
```

---

## Data

Raw data is **not committed**: UNSW-NB15 is large, and the home logs are private network traffic.

### Part A: UNSW-NB15
Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the UNSW Canberra dataset page into `data/unsw/`.

| Split | Rows | Normal | Attack |
|---|---|---|---|
| Train | 175,341 | 56,000 | 119,341 |
| Test | 82,332 | 37,000 | 45,332 |

### Part B: Home network (Zeek + Pi-hole)
Collected on a Raspberry Pi 5 (Raspberry Pi OS / Debian 13, interface `wlan0`) running Zeek and Pi-hole.

- **Normal baseline:** Nov 18 – Nov 25, 2026
- **Connection features:** 675,857 rows (`conn_features.csv`)
- **DNS window features:** 9,834 per-device 5-minute windows (`dns_features.csv`)
- **Attacks:** 6 types, run from a laptop against the Pi only (see `attacks/attack_log.csv`):
  port scan, SSH brute force, data exfiltration (connection-level);
  random-domain (DGA) lookups, beaconing, DNS tunneling (DNS-level)

#### Zeek setup (on the Pi)
```bash
sudo apt install zeek                          # security:zeek OBS repo (Debian_13)
# /opt/zeek/etc/node.cfg      -> interface=wlan0
# /opt/zeek/etc/networks.cfg  -> <local subnet>
echo '@load policy/tuning/json-logs' | sudo tee -a /opt/zeek/share/zeek/site/local.zeek
sudo /opt/zeek/bin/zeekctl deploy
# root crontab: */5 * * * * /opt/zeek/bin/zeekctl cron
```

#### Export + combine logs
```bash
# on the Pi
sudo tar czhf ~/export/zeek-logs.tar.gz -C /opt/zeek/logs .
sudo pihole-FTL sqlite3 /etc/pihole/pihole-FTL.db ".backup /home/<user>/export/pihole.db"
# on the desktop
python src/load_logs.py        # -> conn_all.csv, dns_all.csv
python src/features_home.py    # -> conn_features.csv, dns_features.csv (labeled from attack_log.csv)
```

---

## Running the experiments

```bash
# --- Part A: UNSW-NB15 (shared .npy format, both models read the same arrays) ---
python src/preprocess.py unsw --train data/unsw/UNSW_NB15_training-set.csv \
                               --test  data/unsw/UNSW_NB15_testing-set.csv
python src/vae.py --data_dir data/unsw/processed_unsw --features all        # VAE (5 seeds, early stopping)
python src/gan.py --format npy --data_dir data/unsw/processed_unsw --features all   # GAN
python src/convert_vae_npz.py results_vae/scores_vae_seed0.npz data/unsw/processed_unsw unsw
python src/plotting.py --model gan --dataset unsw
python src/plotting.py --model vae --dataset unsw

# --- Part B: home network (connection + DNS) ---
python src/gan.py      --dataset conn
python src/gan.py      --dataset dns
python src/vae_home.py --dataset conn
python src/vae_home.py --dataset dns
python src/plotting.py --model gan --dataset conn   # and --model vae, --dataset dns, etc.

# --- Live alerting (the end goal) ---
python src/alert.py --conn-log "<path>/conn.HH_00_00-HH_00_00.log.gz"
```

**Threshold:** an alert fires when a score is above the **95th percentile of scores on held-out normal traffic**, so ~5% of normal traffic is flagged by design.

**Metrics:** AUROC, AUPRC, detection rate per attack type at 5% FPR, and false alarms per day (home data).

---

## Feature mismatch (home vs. UNSW)

Home Zeek logs don't contain every UNSW-NB15 feature, so we use a **shared subset**: duration, bytes each way, packets each way, protocol, service, and connection state. This lets the models trained on UNSW and on home traffic be compared on the same feature space. DNS attacks use home-only window features (query count, unique domains, % NXDOMAIN, % TXT, average domain length, average entropy).

---

## Results

Both models trained on normal traffic only; attacks appear only at test time.

| Dataset | GAN AUROC / AUPRC | VAE AUROC / AUPRC | Winner |
|---|---|---|---|
| UNSW-NB15 (hard benchmark) | 0.64 / 0.76 (unstable) | **0.90 / 0.93** (stable) | **VAE** |
| Home connection (easy) | 0.99 / 0.96 (stable) | **1.00 / 0.99** (stable) | tie |
| Home DNS (subtle) | 0.41 / 0.03 (unstable) | **0.88 / 0.29** (stable) | **VAE** |

**Main finding:** On obvious attacks, both models do well. On attacks that blend into normal traffic (UNSW, home DNS), the VAE's ELBO stays stable and ranks attacks reliably, while the GAN discriminator is unstable across epochs and sometimes inverts (AUROC below 0.5). The discriminator estimates "real vs. generated," not probability, so it is unreliable where attacks resemble normal traffic. The ELBO is a true density bound, so it is not.

**Stability (standard deviation of AUROC across training epochs):** GAN 0.15 (UNSW) and 0.21 (home DNS) vs. VAE 0.0006 (home conn) and 0.005 (home DNS) — the VAE's AUROC is roughly 30–300× steadier.

**Per-attack detection at 5% FPR (VAE on UNSW):** Generic 97%, Analysis 92%, Backdoor 91%, DoS 78% caught; Exploits 49%, Worms 27%, Fuzzers 26%, Reconnaissance 13%, Shellcode 1% missed. High-footprint attacks are flagged; stealthy, low-footprint ones are missed.

**Home per-attack:** port scan and SSH brute force caught ~100% by both models; the 200 MB exfiltration transfer was flagged, and the live alerter ranked it the single most anomalous connection of its hour.

**Figures** (in `results/<Dataset>_<Model>_Results/`): AUROC/AUPRC over training (the GAN sawtooth vs. the flat VAE line is the key figure), score histograms, ROC and PR curves, and per-attack detection bars.

---

## Limitations

- UNSW-NB15 is 2015 lab traffic, not live user traffic.
- Home attacks were short, so only a handful of DNS attack windows exist; per-attack DNS percentages are noisy.
- 5-minute DNS windows weakly capture beacon timing, so beaconing is hard for both models.
- A flat 5% threshold produced ~115 alerts per hour on real traffic; a usable deployment needs a higher threshold or filters for benign broadcast/multicast traffic.

---

## Who did what

| Josh | Angelique |
|---|---|
| Zeek + Pi-hole collection, attack simulation, attack log | UNSW-NB15 preprocessing (`preprocess.py`) |
| Home feature pipeline (`load_logs.py`, `features_home.py`) | UNSW VAE training (`vae.py`) |
| GAN (`gan.py`), home VAE (`vae_home.py`), figures | Evaluation metrics and per-attack analysis |
| Alerting script (`alert.py`) | |

Report, discussion, and presentation are shared.

---

## Ethics

- We capture only our own network traffic.
- Simulated attacks target only our own devices (the Pi), never other devices on the shared network.
- Home logs stay private and are not committed to this repository.

---

## References

- An, J., & Cho, S. (2015). VAE-based anomaly detection using reconstruction probability. SNU Data Mining Center.
- Schlegl, T., et al. (2017). Unsupervised anomaly detection with GANs (AnoGAN). IPMI.
- Akcay, S., et al. (2018). GANomaly. ACCV.
- Zenati, H., et al. (2018). Adversarially learned anomaly detection (ALAD). IEEE ICDM.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. IEEE ICDM.
- Nalisnick, E., et al. (2019). Do deep generative models know what they don't know? ICLR.
- Moustafa, N., & Slay, J. (2015). UNSW-NB15. MilCIS.
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. ICLR.
- Goodfellow, I., et al. (2014). Generative adversarial nets. NeurIPS.
- The Zeek Network Security Monitor. https://zeek.org
