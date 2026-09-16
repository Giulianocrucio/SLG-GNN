"""Capture hardware, scheduler, software, and source provenance as JSON."""

import argparse
import datetime
import importlib
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

from brec_common import sha256_file, write_json_atomic


SLURM_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURMD_NODENAME",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_JOB_CPUS_PER_NODE",
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
    "SLURM_JOB_GRES",
)
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONHASHSEED",
)


def _command(command):
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=15,
            check=False,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "output": completed.stdout.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def _package_version(module_name):
    try:
        module = importlib.import_module(module_name)
        return getattr(module, "__version__", "unknown")
    except BaseException as error:
        return "unavailable: {}".format(error)


def _cpu_model():
    try:
        with open("/proc/cpuinfo", "r") as stream:
            for line in stream:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _memory_bytes():
    try:
        with open("/proc/meminfo", "r") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _lscpu_fields(command_result):
    try:
        payload = json.loads(command_result.get("output", ""))
        return {
            item["field"].rstrip(":"): item.get("data")
            for item in payload.get("lscpu", [])
        }
    except (TypeError, ValueError, KeyError):
        return {}


def collect(output_path, couples_path):
    repo_root = Path(__file__).resolve().parents[1]
    lscpu = _command(["lscpu", "--json"])
    if lscpu.get("returncode") != 0:
        lscpu = _command(["lscpu"])

    payload = {
        "captured_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "host": {
            "hostname": socket.gethostname(),
            "fqdn": socket.getfqdn(),
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "logical_cpus_visible": os.cpu_count(),
            "physical_memory_bytes": _memory_bytes(),
            "cpu_topology": _lscpu_fields(lscpu),
            "lscpu": lscpu,
        },
        "scheduler": {
            key: os.environ[key] for key in SLURM_KEYS if key in os.environ
        },
        "thread_environment": {
            key: os.environ[key] for key in THREAD_KEYS if key in os.environ
        },
        "software": {
            "python": sys.version,
            "python_executable": sys.executable,
            "numpy": _package_version("numpy"),
            "networkx": _package_version("networkx"),
            "pandas": _package_version("pandas"),
            "torch": _package_version("torch"),
            "torch_geometric": _package_version("torch_geometric"),
            "compiler_cxx": _command(["c++", "--version"]),
            "compiler_gcc": _command(["gcc", "--version"]),
            "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
        },
        "source": {
            "repository": str(repo_root),
            "git_commit": _command(
                ["git", "rev-parse", "HEAD"]
            ),
            "git_status": _command(
                ["git", "status", "--short"]
            ),
        },
        "dataset": {
            "couples_path": str(couples_path),
            "couples_sha256": (
                sha256_file(couples_path)
                if Path(couples_path).exists() else None
            ),
        },
    }
    write_json_atomic(output_path, payload)
    print("Wrote system and provenance metadata to {}.".format(output_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="stat/results/system_info.json")
    parser.add_argument("--couples", default="run/datasets/couples.npy")
    args = parser.parse_args()
    collect(args.output, args.couples)


if __name__ == "__main__":
    main()
