import json
import os
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
LAB6 = Path(os.environ.get("LAB6", ROOT.parent / "lab6")).expanduser().resolve()
DATA = LAB6 / "dataset_v2" if "LAB6" in os.environ else ROOT / "dataset"
RESULTS = ROOT / "results"
VIDEO = ROOT / "data" / "video" / "test_video.mp4"
VIDEO_TEST = ROOT / "video_test"
DEVICE = 0 if torch.cuda.is_available() else "cpu"

if DEVICE == "cpu":
    torch.set_num_threads(4)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def load_model(cfg):
    weights = ROOT / cfg["weights"]
    if not weights.is_file():
        weights = LAB6 / cfg["weights"]
    model = YOLO(str(weights))
    model.overrides.update(project=str(ROOT / "runs/lr7"), name="predict", exist_ok=True)
    names = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {int(k): v for k, v in names.items()}
    if model.names != names:
        raise ValueError("Порядок классов модели и набора различается")
    return model
