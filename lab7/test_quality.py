from config import DATA, DEVICE, RESULTS, ROOT, load_model, read_json, save_json
from evaluate_frames import evaluate


cfg = read_json(RESULTS / "lr7_mode.json")
model = load_model(cfg)
# test в dataset_v2 побайтно совпадает с исходным test ЛР5.
result = evaluate(model, DATA / "test/images", DATA / "test/labels",
                  cfg["conf"], cfg["imgsz"], DEVICE, cfg["match_iou"])
metrics = model.val(
    data=str(DATA / "data.yaml"), split="test", imgsz=cfg["imgsz"],
    device=DEVICE, batch=1, workers=0, conf=0.001,
    iou=cfg["nms_iou"], plots=True, project=str(ROOT / "runs/lr7"),
    name="test_final"
)
result.update(map50=float(metrics.box.map50), map50_95=float(metrics.box.map))
save_json(RESULTS / "lr7_test.json", result)
print(result)
