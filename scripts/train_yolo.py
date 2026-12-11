"""Fine-tune YOLOv8n to find the 4 rover parts in our camera images.

    python scripts/make_yolo_data.py --out data/yolo --n 200
    python scripts/train_yolo.py --data data/yolo/parts.yaml --epochs 15
    -> models/parts_yolov8n.pt (perception/config.yaml: detector: yolo)
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/yolo/parts.yaml")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default=None, help="cpu, mps (Apple), 0 (CUDA)")
a = ap.parse_args()
m = YOLO("yolov8n.pt")
r = m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=16, workers=2, device=a.device,
            project="runs", name="parts", exist_ok=True, plots=False, fliplr=0.5, mosaic=1.0)
out = Path(__file__).resolve().parents[1] / "models" / "parts_yolov8n.pt"
out.parent.mkdir(exist_ok=True)
shutil.copy(Path(r.save_dir) / "weights" / "best.pt", out)
print("saved", out)
