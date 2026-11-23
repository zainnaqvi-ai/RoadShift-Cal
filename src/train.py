"""Run the single approved fine-tune. Start in a fresh checkout to reproduce it."""
import os
import shutil
import subprocess
import time
import yaml

from src.experiment import (BEST, CFG, FROZEN, PREPARED, RESULTS, ROOT, image_path, load_json,
                            local_yolo, manifest, save_json, sha, verify_freeze, verify_prepared)


def main():
    verify_freeze()
    run = RESULTS / "training"
    journal = run / "training.json"
    if BEST.exists() or (run / "run").exists() or journal.exists():
        raise SystemExit("The primary run already exists. See results/training.")
    YOLO = local_yolo()
    import torch
    original = ROOT / "models/yolov8n.pt"
    source_sha = sha(original)
    if source_sha != load_json(ROOT / "results/phase1/benchmark.json")["weights_sha256"]:
        raise ValueError("Pretrained weights changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 0 unavailable")
    spec = {"path": PREPARED.as_posix(), "names": CFG["classes"]}
    for key, split, size in (("train", "japan_train", 700), ("val", "japan_validation", 120)):
        rows = manifest(split)
        if len(rows) != size:
            raise ValueError(f"Unexpected {split} size")
        verify_prepared(rows)
        listing = PREPARED / f"main_{key}.txt"
        listing.write_text("".join(image_path(r).as_posix() + "\n" for r in rows))
        spec[key] = listing.as_posix()
    data = PREPARED / "main.yaml"
    data.write_text(yaml.safe_dump(spec))
    os.chdir(original.parent)
    model = YOLO(original)
    run.mkdir(parents=True, exist_ok=True)
    # Exclusive marker prevents a second launch from racing the first.
    with journal.open("x") as f:
        f.write("{}")
    start = time.perf_counter()
    epochs = []
    record = dict(protocol_commit=FROZEN, pretrained_sha256=source_sha, completed=False, epochs=epochs)

    def end_epoch(trainer):
        number = int(trainer.epoch) + 1
        if len(epochs) >= number:
            return
        epochs.append(dict(epoch=number, elapsed_s=time.perf_counter()-start,
                           fitness=float(trainer.fitness), amp=bool(trainer.amp),
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        save_json(journal, record)

    model.add_callback("on_fit_epoch_end", end_epoch)
    torch.cuda.reset_peak_memory_stats()
    with (run / "gpu.csv").open("w") as telemetry:
        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,temperature.gpu,memory.used",
                                    "--format=csv", "-l", "1"], stdout=telemetry, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            model.train(data=str(data), imgsz=416, batch=4, device=0, amp=True, seed=CFG["seed"],
                        deterministic=True, project=str(run), name="run", plots=False, save=True,
                        **CFG["proposed_main"])
            best_epoch = max(epochs, key=lambda r: (r["fitness"], r["epoch"]))["epoch"]
            BEST.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model.trainer.best, BEST)
            record.update(completed=True, best_epoch=best_epoch, best_sha256=sha(BEST))
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
            record.update(elapsed_s=time.perf_counter()-start,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            save_json(journal, record)


if __name__ == "__main__":
    main()
