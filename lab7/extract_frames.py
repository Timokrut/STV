import cv2
import numpy as np

from config import VIDEO, VIDEO_TEST
from preprocess import prepare_frame


FRAME_COUNT = 30
directory = VIDEO_TEST / "images"
directory.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(str(VIDEO))
try:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < FRAME_COUNT:
        raise ValueError("В ролике меньше 30 кадров")
    indices = np.linspace(0, total - 1, FRAME_COUNT, dtype=int)
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Не прочитан кадр {index}")
        target = directory / f"test_video_{index:06d}.png"
        if not cv2.imwrite(str(target), prepare_frame(frame)):
            raise RuntimeError(f"Кадр не сохранён: {target}")
finally:
    cap.release()
