#!/usr/bin/env python3
"""Record hardware/software configuration for benchmark reproducibility."""
import json
import os
import platform
import shutil
import subprocess


def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "compiler": _run(["g++", "--version"]),
        "cmake": _run(["cmake", "--version"]),
        "lscpu": _run(["lscpu"]),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"]) if shutil.which("nvidia-smi") else None,
        "jetson_release": _run(["cat", "/etc/nv_tegra_release"]),
    }
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
