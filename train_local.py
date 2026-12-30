"""Train, track, test and package the RoadGuardian model. Safe to run again: it resumes."""
import csv, ctypes, json, os, shutil, sys
from pathlib import Path
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA, PROJECT = HERE / "dataset/data.yaml", HERE / "training"
RUN = "rdd2022_india_pothole_yolo11s"
DEVICE = os.environ.get("RG_DEVICE", "0")
EPOCHS, IMGSZ = int(os.environ.get("RG_EPOCHS", 100)), int(os.environ.get("RG_IMGSZ", 640))
BATCH = int(os.environ.get("RG_BATCH", -1))
KEYS = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)"}

def track_accuracy(model):
    def log(trainer):
        path = Path(trainer.save_dir) / "accuracy_log.csv"
        rows = list(csv.DictReader(open(path))) if path.exists() else []
        row = {"epoch": trainer.epoch + 1, **{k: round(float(trainer.metrics.get(v, 0)), 4) for k, v in KEYS.items()}}
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, row)
            if not rows: w.writeheader()
            w.writerow(row)
        print("[accuracy]", row, flush=True)
    model.add_callback("on_model_save", log)
    return model

def evaluate(weights, split):
    m = YOLO(weights).val(data=str(DATA), split=split, imgsz=IMGSZ, device=DEVICE, plots=True, workers=2,
                          project=str(PROJECT), name=f"{RUN}_{split}", exist_ok=True)
    return {"precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
            "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)}

def save_plot(src, dst):
    if src.exists(): return shutil.copy(src, dst)
    shutil.copy(src.with_suffix(".svg"), dst.with_suffix(".svg"))

def main():
    if DEVICE != "cpu":
        assert torch.cuda.is_available(), "GPU is not available"
    if sys.platform == "win32":  # stay awake while this process runs; no power setting is changed
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    run = PROJECT / RUN
    last, best = run / "weights/last.pt", run / "weights/best.pt"
    epoch = torch.load(last, map_location="cpu", weights_only=False)["epoch"] if last.exists() else None
    if epoch is None:
        track_accuracy(YOLO("yolo11s.pt")).train(
            data=str(DATA), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=20, device=DEVICE, workers=2, seed=42,
            project=str(PROJECT), name=RUN, exist_ok=True, plots=True, save=True)
    elif epoch != -1:
        track_accuracy(YOLO(last)).train(resume=True)
    final = PROJECT / "final"
    final.mkdir(parents=True, exist_ok=True)
    report = {"val": evaluate(best, "val"), "test": evaluate(best, "test"),
              "epochs_run": len(list(csv.DictReader(open(run / "accuracy_log.csv")))),
              "dataset": json.loads((DATA.parent / "audit.json").read_text())["splits"]}
    (final / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    for src, name in [(best, "best.pt"), (DATA, "data.yaml"), (run / "results.csv", "results.csv"),
                      (run / "accuracy_log.csv", "accuracy_log.csv"), (run / "args.yaml", "training_config.yaml")]:
        shutil.copy(src, final / name)
    test = PROJECT / f"{RUN}_test"
    save_plot(test / "confusion_matrix.png", final / "confusion_matrix.png")
    save_plot(test / "BoxPR_curve.png", final / "PR_curve.png")
    YOLO(final / "best.pt").export(format="onnx", imgsz=IMGSZ, device="cpu")
    print("DONE", json.dumps(report["test"]))

if __name__ == "__main__":
    main()
