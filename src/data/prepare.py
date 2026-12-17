"""Download the Kenneth R. French daily industry portfolios and convert them to parquet.

    python -m src.data.prepare            # all universes (ind10, ind30, ind49)

Outputs: data/processed/<universe>.parquet (daily simple returns as decimals, plus MKT and RF),
data/processed/splits.json (split sizes) and data/raw/MANIFEST.json (sha256 of every download).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src.config import DATA_END, DATA_PROC, DATA_RAW, DATA_START, FACTORS, FRENCH_URL, SPLITS, UNIVERSES


def parse_french_csv(text: str, marker: str | None = None) -> pd.DataFrame:
    """Parse one table of a French-library CSV. Returns decimal returns indexed by date.

    The files hold several tables separated by blank lines; `marker` selects the table whose
    title line contains it (None = the first table). Missing values (-99.99, -999) become NaN.
    """
    lines = text.splitlines()
    start = 0
    if marker is not None:
        start = next(i for i, line in enumerate(lines) if marker in line) + 1
    head = next(i for i in range(start, len(lines)) if lines[i].startswith(","))
    cols = [c.strip() for c in lines[head].split(",")[1:]]
    dates, rows = [], []
    for line in lines[head + 1:]:
        parts = line.split(",")
        key = parts[0].strip()
        if len(parts) != len(cols) + 1 or len(key) != 8 or not key.isdigit():
            break
        dates.append(key)
        rows.append([float(p) for p in parts[1:]])
    df = pd.DataFrame(rows, columns=cols, index=pd.to_datetime(dates, format="%Y%m%d"))
    df = df.mask(df <= -99.0) / 100.0
    df.index.name = "date"
    return df


def download(name: str, force: bool = False) -> str:
    """Fetch <name>_CSV.zip into data/raw (cached) and return the CSV text."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = DATA_RAW / f"{name}_CSV.zip"
    if force or not path.exists():
        url = FRENCH_URL.format(name=name)
        print(f"downloading {url}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    blob = path.read_bytes()
    manifest_path = DATA_RAW / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[path.name] = {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
        "recorded": manifest.get(path.name, {}).get("recorded") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def build_universe(universe: str, force: bool = False) -> pd.DataFrame:
    ind = parse_french_csv(download(UNIVERSES[universe], force), "Average Value Weighted Returns")
    fac = parse_french_csv(download(FACTORS, force))
    df = ind.join(fac[["Mkt-RF", "RF"]], how="inner").loc[DATA_START:DATA_END]
    # Start at the first date after which no industry has a missing value.
    bad = df[ind.columns].isna().any(axis=1)
    if bad.any():
        df = df.loc[df.index > bad[bad].index.max()]
    df["MKT"] = df.pop("Mkt-RF") + df["RF"]
    assert not df.isna().any().any() and df.index.is_monotonic_increasing
    return df.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="*", default=list(UNIVERSES))
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    summary = {}
    for u in args.universes:
        df = build_universe(u, args.force)
        df.to_parquet(DATA_PROC / f"{u}.parquet")
        sizes = {p: int(len(df.loc[a:b])) for p, (a, b) in SPLITS.items()}
        summary[u] = {"assets": df.shape[1] - 2, "days": len(df), "first": str(df.index[0].date()),
                      "last": str(df.index[-1].date()), "split_days": sizes}
        print(u, summary[u])
    (DATA_PROC / "splits.json").write_text(json.dumps({"splits": SPLITS, "universes": summary}, indent=2))


if __name__ == "__main__":
    main()
