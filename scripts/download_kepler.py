"""Re-download the bundled Kepler sample from MAST with lightkurve (optional).

The demo already ships the CSVs in data/kepler_q1/, so this script is only needed
to verify provenance or to add more stars:

    pip install lightkurve
    python scripts/download_kepler.py                 # rebuild the bundled 25 stars
    python scripts/download_kepler.py --kic 757450    # add another star

Selection: Kepler mission, Kepler pipeline (author), long cadence, quarter 1.
Preprocessing: drop NaNs, normalise, flatten (Savitzky-Golay, window 401, order 2).
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "kepler_q1"
RAW_DIR = ROOT / "data" / "raw"


def bundled_kics() -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in OUT_DIR.glob("kic_*_q1_long.csv"))


def download(kic: int, overwrite: bool) -> None:
    from lightkurve import search_lightcurve

    path = OUT_DIR / f"kic_{kic}_q1_long.csv"
    if path.exists() and not overwrite:
        print(f"KIC {kic}: exists, skipping (use --overwrite to refresh)")
        return
    result = search_lightcurve(f"KIC {kic}", mission="Kepler", author="Kepler", cadence="long", quarter=1)
    if len(result) == 0:
        raise SystemExit(f"KIC {kic}: no Kepler Q1 long-cadence product found")
    lc = result.download(download_dir=str(RAW_DIR))
    lc = lc.remove_nans().normalize().flatten(window_length=401, polyorder=2)
    import pandas as pd

    pd.DataFrame({
        "Time (days)": lc.time.value,
        "Flux": lc.flux.value,
        "Flux Error": lc.flux_err.value,
    }).to_csv(path, index=False)
    print(f"KIC {kic}: wrote {path.relative_to(ROOT)} ({len(lc)} cadences)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kic", type=int, nargs="*", help="KIC IDs (default: the bundled stars)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kic in args.kic or bundled_kics():
        download(kic, overwrite=args.overwrite or not args.kic)


if __name__ == "__main__":
    main()
