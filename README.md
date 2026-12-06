# Network Anomaly Detection: VAE vs. GAN

**CS 4331 Generative AI, Texas Tech University, Fall 2026**
Josh Longoria · Angelique [last name] · Instructor: Dr. Stas Tiomkin

We train a **Variational Autoencoder (VAE)** and a **Generative Adversarial Network (GAN)** only on *normal* network traffic, then compare how well each one flags attacks:

- **VAE score:** −ELBO (a low ELBO means the model finds the connection unlikely)
- **GAN score:** 1 − D(x) (a low discriminator "realness" score means suspicious)

We test on two datasets:

1. **Part A: UNSW-NB15**, a labeled benchmark with 9 attack types (main experiment)
2. **Part B: our own home network**, logged with Zeek and Pi-hole on a Raspberry Pi 5, with attacks we simulate ourselves (real-world extension)

Attacks are **never used for training**. They only appear in the test data.

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── data/                  # not committed (see "Data" below)
│   ├── unsw/              # UNSW-NB15 training + testing CSVs
│   └── home/              # exported Zeek logs + Pi-hole database
├── src/
│   ├── preprocess.py      # one-hot, log(1+x), scaling fit on normal rows only
│   ├── vae.py             # VAE model + training
│   ├── gan.py             # GAN model + training (saves checkpoints)
│   ├── evaluate.py        # AUROC, AUPRC, detection rate @ 5% FPR, per attack type
│   ├── load_logs.py       # combine Zeek conn/dns logs into conn_all.csv / dns_all.csv (Joshua)
│   ├── features_home.py   # home logs -> feature rows + attack labels   (Joshua)
│   └── alert.py           # score new Zeek logs and print alerts          (Joshua)
├── attacks/
│   ├── attack_log.csv     # date, attack, attacker IP, target IP, start, end, command (Joshua)
│   ├── dga_lookups.py     # random-domain DNS lookups                     
│   └── beacon.py          # same odd domain every 60 s                     
├── results/               # figures + results tables
└── report/                # final report + slides
```

---

## Setup

Python 3.11+.

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
torch
pandas
numpy
scikit-learn
matplotlib
```

---

## Data

Raw data is **not committed**: UNSW-NB15 is large, and the home logs are private network traffic.

### Part A: UNSW-NB15
Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the UNSW Canberra dataset page and place them in `data/unsw/`.

| Split | Rows | Normal | Attack |
|---|---|---|---|
| Train | 175,341 | 56,000 | 119,341 |
| Test | 82,332 | 37,000 | 45,332 |

### Part B: Home network (Zeek + Pi-hole)
Collected on a Raspberry Pi 5 (Raspberry Pi OS / Debian 13, interface `wlan0`) running Zeek and Pi-hole.

- **Normal baseline:** Nov 18 – Nov 25, 2026
- **conn.log:** 322,868 connections as of Nov 23 (update after final export)
- **Attacks:** simulated from a separate laptop against the Pi only (see `attacks/attack_log.csv`)

#### Zeek setup (on the Pi)
```bash
sudo apt install zeek                          # from the security:zeek OBS repo (Debian_13)
# /opt/zeek/etc/node.cfg      -> interface=wlan0
# /opt/zeek/etc/networks.cfg  -> <local subnet>
echo '@load policy/tuning/json-logs' | sudo tee -a /opt/zeek/share/zeek/site/local.zeek
sudo /opt/zeek/bin/zeekctl deploy
# root crontab: */5 * * * * /opt/zeek/bin/zeekctl cron
```

#### Export logs from the Pi
```bash
mkdir -p ~/export
sudo tar czhf ~/export/zeek-logs.tar.gz -C /opt/zeek/logs .
sudo pihole-FTL sqlite3 /etc/pihole/pihole-FTL.db ".backup /home/<user>/export/pihole.db"
sudo chown -R <user>: ~/export
```
Copy to the desktop and unpack:
```powershell
scp <user>@<pi-ip>:~/export/* .\data\home\
tar xzf .\data\home\zeek-logs.tar.gz -C .\data\home\zeek
```

#### Combine logs
```bash
python src/load_logs.py     # writes conn_all.csv and dns_all.csv
```

---

## Running the experiments

```bash
# Part A: UNSW-NB15
python src/preprocess.py --dataset unsw
python src/vae.py        --dataset unsw --seeds 5
python src/gan.py        --dataset unsw --seeds 5
python src/evaluate.py   --dataset unsw

# Part B: home network
python src/features_home.py
python src/vae.py        --dataset home
python src/evaluate.py   --dataset home
```

*(Script arguments are a plan; update them to match the final code.)*

**Threshold:** an alert fires when a score is above the **95th percentile of scores on held-out normal traffic**, so about 5% of normal traffic is flagged by design.

**Metrics:** AUROC, AUPRC, detection rate per attack type at 5% FPR, FPR at 95% TPR, and false alarms per day (home data only).

---

## Feature mismatch

Home Zeek logs don't contain every UNSW-NB15 feature. We handle this two ways:

1. **Shared subset:** duration, bytes each way, packets each way, protocol, service and connection state. This lets a UNSW-trained model run on home traffic.
2. **Retrain at home:** a fresh VAE trained on our own normal days.

The gap between the two is our generalization result.

---

## Results

*To be filled in.* Figures go in `results/`:

- ROC and PR curves (VAE vs. GAN)
- Score histograms (normal vs. attack)
- Detection rate per attack type
- GAN discriminator drift over training epochs

---

## Who did what

| Joshua | Angelique |
|---|---|
| Zeek + Pi-hole data collection | UNSW-NB15 preprocessing |
| Simulated attacks + attack log | VAE and GAN training |
| Home feature extraction, alerting script | Evaluation (AUROC, AUPRC, per-attack results) |



Report, discussion and presentation are shared.

---

## Status

- [X]  Zeek + Pi-hole data collection
- [X]  Simulated attacks + attack log
- [X]  Home feature extraction
- [ ]  alerting script
- [X]  UNSW-NB15 preprocessing
- [X]  VAE training
- [X]  GAN training
- [ ]  Evaluation (AUROC, AUPRC, per-attack results)
- [ ]  Report
- [X]  Presentation

---

## Ethics

- We capture only our own network traffic.
- Simulated attacks target only our own devices (the Pi), never other devices on the shared network.
- Home logs stay private and are not committed to this repository.

---

## References

- An, J., & Cho, S. (2015). Variational autoencoder based anomaly detection using reconstruction probability.
- Schlegl, T., et al. (2017). Unsupervised anomaly detection with GANs (AnoGAN). IPMI.
- Akcay, S., et al. (2018). GANomaly. ACCV.
- Zenati, H., et al. (2018). Adversarially learned anomaly detection (ALAD). ICDM.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. ICDM.
- Nalisnick, E., et al. (2019). Do deep generative models know what they don't know? ICLR.
- Moustafa, N., & Slay, J. (2015). UNSW-NB15. MilCIS.
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. ICLR.
- Goodfellow, I., et al. (2014). Generative adversarial nets. NeurIPS.
- Zeek Network Security Monitor: https://zeek.org
