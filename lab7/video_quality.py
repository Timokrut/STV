import numpy as np

from config import DEVICE, RESULTS, VIDEO_TEST, load_model, read_json, save_json
from evaluate_frames import evaluate


def brightness(image, factor):
    value = image.astype(np.float32) * factor
    return np.clip(value, 0, 255).astype(np.uint8)


cfg = read_json(RESULTS / "lr7_mode.json")
model = load_model(cfg)
args = (model, VIDEO_TEST / "images", VIDEO_TEST / "labels",
        cfg["conf"], cfg["imgsz"], DEVICE, cfg["match_iou"])

video_result = evaluate(*args)
save_json(RESULTS / "lr7_video_quality.json", video_result)

rows = []
for factor in (0.6, 1.0, 1.4):
    result = evaluate(*args, transform=lambda image: brightness(image, factor))
    rows.append(dict(factor=factor, **result))
    print(factor, result)
save_json(RESULTS / "lr7_brightness.json", rows)
