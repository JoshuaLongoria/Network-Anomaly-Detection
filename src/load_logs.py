"""Combine exported Zeek log files into consolidated CSV files."""
import glob
import os
import pandas as pd

ZEEK_DIR = "data/home"         # where the Pi export was unpacked (dated dirs + current/)
OUT_DIR = "data/home"         # where conn_all.csv / dns_all.csv go


def load(log_type: str) -> pd.DataFrame:
    """Read every archived + live Zeek log of one type into one DataFrame."""
    files = sorted(glob.glob(f"{ZEEK_DIR}/*/{log_type}.*.log.gz") +
                   glob.glob(f"{ZEEK_DIR}/current/{log_type}.log"))
    if not files:
        raise FileNotFoundError(f"No {log_type} logs found under {ZEEK_DIR}")

    frames = []
    for i, f in enumerate(files, 1):
        frames.append(pd.read_json(f, lines=True))
        if i % 10 == 0:
            print(f"  {log_type}: read {i}/{len(files)} files")

    df = pd.concat(frames, ignore_index=True)
    # Zeek's ts is seconds since 1970 (UTC) -> readable Chicago time
    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("America/Chicago")
    print(f"{log_type}: {len(files)} files, {len(df):,} rows")
    return df


def main() -> None:
    """Combine Zeek conn and DNS logs into conn_all.csv and dns_all.csv."""
    for log_type in ["conn", "dns"]:
        df = load(log_type)
        df.to_csv(os.path.join(OUT_DIR, f"{log_type}_all.csv"), index=False)


if __name__ == "__main__":
    main()