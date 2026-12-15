"""Download the ABIDE I phenotype table and CC200 ROI time series (C-PAC, filt_global)."""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
DATA = Path(__file__).resolve().parent / "data"


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return None
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as r:
                body = r.read()
                expected = int(r.headers["Content-Length"])
            if len(body) != expected:
                raise IOError("short read")
            dest.write_bytes(body)
            return None
        except Exception as exc:
            err = f"{dest.name}: {exc}"
    return err


def main():
    (DATA / "rois").mkdir(parents=True, exist_ok=True)
    pheno = DATA / "phenotypic.csv"
    err = fetch(BASE + "Phenotypic_V1_0b_preprocessed1.csv", pheno)
    if err:
        sys.exit(err)
    with open(pheno, newline="") as f:
        ids = [r["FILE_ID"] for r in csv.DictReader(f) if r["FILE_ID"] != "no_filename"]
    print("participants with a file:", len(ids))
    url = BASE + "Outputs/cpac/filt_global/rois_cc200/{}_rois_cc200.1D"
    with ThreadPoolExecutor(16) as ex:
        errors = [e for e in ex.map(lambda i: fetch(url.format(i), DATA / "rois" / f"{i}.1D"), ids) if e]
    print("downloaded:", len(list((DATA / "rois").glob("*.1D"))), "errors:", errors)


if __name__ == "__main__":
    main()
