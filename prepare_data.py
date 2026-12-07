from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parent
ARCHIVE_URL = "https://zenodo.org/records/13119174/files/datasets.zip?download=1"
ARCHIVE_SHA256 = "3d038505f900b904363c1cd9653aa87e48a47ee1c9b455597d1c6802a2016a87"


def prepare(archive_path=None):
    if archive_path is None:
        with urlopen(ARCHIVE_URL, timeout=60) as response:
            contents = response.read()
    else:
        contents = archive_path.read_bytes()
    if sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The archive checksum does not match the published benchmark copy.")

    manifest = json.loads((ROOT / "results/cv_splits.json").read_bytes())["datasets"]
    converted = {}
    with ZipFile(BytesIO(contents)) as archive:
        for dataset, expected in manifest.items():
            raw = archive.read(f"data/{dataset}_R.dat")
            frame = pd.read_csv(BytesIO(raw), sep=r"\s+", index_col=0)
            csv = frame.to_csv(index=False, lineterminator="\r\n")
            if dataset == "balance-scale":
                csv = "\r\n".join(
                    ",".join("0" if value == "0.0" else value for value in line.split(","))
                    for line in csv.split("\r\n")
                )
            payload = csv.encode("utf-8")
            if sha256(payload).hexdigest() != expected["csv_sha256"]:
                raise ValueError(f"Converted dataset differs from the original run: {dataset}")
            converted[dataset] = payload

    target = ROOT / "data/datasets"
    target.mkdir(parents=True, exist_ok=True)
    for dataset, payload in converted.items():
        (target / f"{dataset}.csv").write_bytes(payload)
    print(f"Prepared and verified {len(converted)} datasets.")


if __name__ == "__main__":
    parser = ArgumentParser(description="Prepare the published ODTE benchmark datasets.")
    parser.add_argument("--archive", type=Path, help="Use an existing author datasets.zip instead of downloading it.")
    prepare(parser.parse_args().archive)
