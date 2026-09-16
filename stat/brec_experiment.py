"""Run the complete BREC expressivity and runtime experiment."""

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from brec_common import sha256_file
from create_brec_report import create_report


# Set this to 1 for a single timing iteration or 3 for the thesis protocol.
BREC_ITERATIONS = 1

STAT_DIR = Path(__file__).resolve().parent
REPO_ROOT = STAT_DIR.parent
RESULT_DIR = STAT_DIR / "results"
RESULT_FILE = RESULT_DIR / "brec_results.txt"

BREC_REVISION = "d09e8c349a8bbc0882d2932f7b37b2726f576ce9"
BREC_URL = (
    "https://raw.githubusercontent.com/GraphPKU/BREC/"
    + BREC_REVISION
    + "/BREC_data_all.zip"
)
BREC_V3_SHA256 = (
    "6975d172d27aedcdf4eb2c747450ede7"
    "928c111caeb2689fbc67e6b62fbd5562"
)
BREC_DIR = REPO_ROOT / "run" / "datasets"
BREC_ZIP_PATH = BREC_DIR / "BREC_data_all.zip"
BREC_V3_PATH = BREC_DIR / "brec_v3.npy"
BREC_COUPLES_PATH = BREC_DIR / "couples.npy"


def _set_benchmark_environment():
    os.environ.update({
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })


def _run(script, *arguments):
    command = [sys.executable, str(script)] + [str(item) for item in arguments]
    print("\n>>> {}".format(" ".join(command)))
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def _download_brec():
    BREC_DIR.mkdir(parents=True, exist_ok=True)
    if (
        BREC_V3_PATH.exists()
        and sha256_file(BREC_V3_PATH) == BREC_V3_SHA256
    ):
        print("Validated BREC dataset at {}.".format(BREC_V3_PATH))
        return

    temporary_path = BREC_V3_PATH.with_name(BREC_V3_PATH.name + ".tmp")
    print("Downloading BREC dataset from {}...".format(BREC_URL))
    try:
        urllib.request.urlretrieve(BREC_URL, str(BREC_ZIP_PATH))
        with zipfile.ZipFile(str(BREC_ZIP_PATH), "r") as archive:
            member = next(
                (
                    name for name in archive.namelist()
                    if Path(name).name == "brec_v3.npy"
                ),
                None,
            )
            if member is None:
                raise RuntimeError("BREC archive does not contain brec_v3.npy")
            with archive.open(member) as source:
                with temporary_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
        actual_hash = sha256_file(temporary_path)
        if actual_hash != BREC_V3_SHA256:
            raise RuntimeError(
                "BREC checksum mismatch: expected {}, got {}".format(
                    BREC_V3_SHA256, actual_hash
                )
            )
        os.replace(str(temporary_path), str(BREC_V3_PATH))
    finally:
        for path in (temporary_path, BREC_ZIP_PATH):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def _prepare_pairs():
    if not BREC_COUPLES_PATH.exists() and not BREC_V3_PATH.exists():
        _download_brec()
    elif BREC_V3_PATH.exists() and sha256_file(BREC_V3_PATH) != BREC_V3_SHA256:
        _download_brec()
    _run(STAT_DIR / "create_pairs.py")


def main():
    if BREC_ITERATIONS not in (1, 3):
        raise ValueError("BREC_ITERATIONS must be either 1 or 3")

    _set_benchmark_environment()
    _prepare_pairs()
    _run(STAT_DIR / "collect_system_info.py")
    _run(STAT_DIR / "create_pairs_l2.py")
    _run(
        STAT_DIR / "run_brec_experiment.py",
        "--passes",
        BREC_ITERATIONS,
    )
    create_report(
        experiment_file=RESULT_DIR / "brec_experiment.csv",
        transform_file=RESULT_DIR / "l2_transform_times.csv",
        report_file=RESULT_FILE,
        json_file=RESULT_DIR / "brec_report.json",
        passes=BREC_ITERATIONS,
    )
    _run(STAT_DIR / "tools" / "create_runtime_distribution_plots.py")

    result = RESULT_FILE.read_text(encoding="utf-8")
    print("\n" + result, end="")
    print("result_file={}".format(RESULT_FILE))


if __name__ == "__main__":
    main()
