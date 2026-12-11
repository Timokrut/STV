from config import DATA, DEVICE, RESULTS, ROOT, load_model, read_json, save_json
from evaluate_frames import evaluate


cfg = read_json(ROOT / "selected_model.json")
model = load_model(cfg)
rows = []
for conf in (0.15, 0.35, 0.55):
    result = evaluate(model, DATA / "valid/images", DATA / "valid/labels",
                      conf, cfg["imgsz"], DEVICE)
    if result["F1"] is None:
        raise ValueError("В valid нет размеченных объектов")
    rows.append(dict(conf=conf, **result))

best = max(rows, key=lambda row: (row["F1"], row["P"], row["conf"]))
cfg.update(conf=best["conf"], nms_iou=0.7, match_iou=0.5)
save_json(RESULTS / "lr7_mode.json", cfg)
save_json(RESULTS / "lr7_thresholds.json", rows)
print("Выбранный порог:", best["conf"])
