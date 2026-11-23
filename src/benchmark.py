"""Two-epoch feasibility entry point. Always starts at the original COCO weights."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
for folder in (".local/ultralytics", ".local/matplotlib"):
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".local/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local/matplotlib"))
os.environ.setdefault("YOLO_OFFLINE", "true")
import torch
import yaml
from ultralytics import YOLO, settings

OUT = ROOT / "results/phase1"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def benchmark_data(out):
    data_dir = ROOT / "data/prepared"
    rng = random.Random(CFG["seed"])
    spec = {"path": data_dir.as_posix(), "names": CFG["classes"]}
    counts = {}
    for which, key in (("train", "train"), ("validation", "val")):
        split = f"japan_{which}"
        with (ROOT / f"data/manifests/{split}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if any(r["country"] != "Japan" or r["split"] != split for r in rows):
            raise ValueError("Unexpected benchmark partition")
        chosen = sorted(r["id"] for r in rng.sample(rows, CFG["benchmark"][which]))
        class_boxes = dict.fromkeys(CFG["classes"], 0)
        for image_id in chosen:
            label = data_dir / "labels" / split / f"{image_id}.txt"
            for line in label.read_text().splitlines():
                class_boxes[CFG["classes"][int(line.split()[0])]] += 1
        counts[which] = {"sample": len(chosen), "full": len(rows), "boxes_by_class": class_boxes}
        (out / f"benchmark_{key}_ids.txt").write_text("\n".join(chosen) + "\n")
        listing = data_dir / f"benchmark_{key}.txt"
        listing.write_text("".join((data_dir / "images" / split / f"{i}.jpg").as_posix() + "\n" for i in chosen))
        spec[key] = listing.as_posix()
    path = data_dir / "benchmark.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path, counts


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / "benchmark.json"
    if out_file.exists() and json.loads(out_file.read_text()).get("completed"):
        raise SystemExit("Completed benchmark already recorded")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    settings.update({"sync": False, "weights_dir": str(ROOT / "models")})
    weights = ROOT / "models/yolov8n.pt"
    # Ultralytics looks for its auxiliary AMP self-test weight by basename.
    os.chdir(weights.parent)
    path, counts = benchmark_data(out)
    model = YOLO(weights)
    records = []
    state = {}
    telemetry = []
    stop = threading.Event()
    started = time.perf_counter()

    def sample_gpu():
        while not stop.is_set():
            try:
                line = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu,memory.used",
                     "--format=csv,noheader,nounits"], text=True, timeout=8).strip()
                temp, mem = map(int, line.split(","))
                telemetry.append([round(time.perf_counter()-started, 3), temp, mem])
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(1)

    def epoch_start(trainer):
        torch.cuda.synchronize()
        state["start"] = time.perf_counter()

    def train_end(trainer):
        torch.cuda.synchronize()
        state["training"] = time.perf_counter() - state["start"]

    def epoch_end(trainer):
        # Some versions call this event again after evaluating best.pt.
        epoch = int(trainer.epoch) + 1
        if len(records) >= epoch:
            return
        torch.cuda.synchronize()
        records.append(dict(epoch=epoch, train_s=state["training"],
                            train_and_val_s=time.perf_counter()-state["start"],
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))

    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_train_epoch_end", train_end)
    model.add_callback("on_fit_epoch_end", epoch_end)
    monitor = threading.Thread(target=sample_gpu, daemon=True)
    monitor.start()
    torch.cuda.reset_peak_memory_stats()
    result = {"completed": False, "seed": CFG["seed"], "counts": counts,
              "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "python": platform.python_version(), "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    try:
        model.train(data=str(path), model=str(weights), epochs=2, imgsz=416, batch=4,
                    device=0, amp=True, workers=0, cache=False, seed=CFG["seed"],
                    deterministic=True, optimizer="AdamW", lr0=0.001, patience=3,
                    close_mosaic=0, plots=False, project=str(out), name="run",
                    verbose=False, save=False)
        if len(records) != 2:
            raise RuntimeError(f"Expected two epoch records, found {len(records)}")
        result.update(completed=True, amp_active=bool(model.trainer.amp),
                      run_directory=model.trainer.save_dir.relative_to(ROOT).as_posix())
        r = records[-1]
        train_ratio = counts["train"]["full"]/counts["train"]["sample"]
        val_ratio = counts["validation"]["full"]/counts["validation"]["sample"]
        result["estimated_seconds_per_full_epoch"] = (r["train_s"]*train_ratio +
                    (r["train_and_val_s"]-r["train_s"])*val_ratio)
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        stop.set()
        monitor.join(timeout=10)
        result.update(epochs=records, elapsed_seconds=time.perf_counter()-started,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      peak_temperature_c=max((t[1] for t in telemetry), default=None),
                      peak_device_used_mib=max((t[2] for t in telemetry), default=None))
        with (out / "benchmark_telemetry.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "temperature_c", "device_used_mib"])
            writer.writerows(telemetry)
        out_file.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true",
                        help="Write a separate local reproduction alongside the frozen evidence")
    args = parser.parse_args()
    main(ROOT / ".local/benchmark-reproduction" if args.reproduce else OUT)
