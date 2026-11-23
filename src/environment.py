"""Record the actual interpreter, libraries, driver and a CUDA computation."""
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    driver = subprocess.check_output(["nvidia-smi"], text=True)
    report = dict(os=platform.platform(), edition=platform.win32_edition(), cpu=cpu,
                  logical_processors=psutil.cpu_count(), physical_cores=psutil.cpu_count(logical=False),
                  ram_visible_bytes=psutil.virtual_memory().total, python=platform.python_version(),
                  gpu_query=gpu, torch_cuda_available=torch.cuda.is_available(), torch_runtime=torch.version.cuda)
    if torch.cuda.is_available():
        report["cuda_tensor_sum"] = float(torch.arange(4, device="cuda:0").sum().item())
    report["packages"] = {p: metadata.version(p) for p in (
        "torch", "torchvision", "ultralytics", "numpy", "pandas", "scikit-learn", "opencv-python",
        "pillow", "matplotlib", "pytest", "pyyaml")}
    dest = ROOT / "results/phase1"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "environment.json").write_text(json.dumps(report, indent=2) + "\n")
    (dest / "nvidia-smi.txt").write_text(driver)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
