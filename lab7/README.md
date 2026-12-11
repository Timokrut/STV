# Лабораторная работа 7

Вариант 15 соответствует варианту 5 из таблицы. Объект — дефекты поверхности кузова. Классы ЛР5 и ЛР6: `dent` (вмятина), `rust` (коррозия), `scratch` (царапина).

## Запуск

Из каталога `lab7` на Python 3.12. Для Linux и macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate_frames.py
python select_threshold.py
python test_quality.py
python run_video.py
python video_quality.py
```

В Windows окружение создаётся командой `py -3.12 -m venv .venv`, а в PowerShell активируется командой `.venv\Scripts\Activate.ps1`.

Модель `weights/best.pt`, данные `dataset/valid` и `dataset/test`, исходный ролик и его ручная разметка находятся в `lab7`. GPU необязательна. Если CUDA недоступна, модель автоматически запускается на CPU. Для CPU-версии PyTorch в Linux и Windows перед установкой остальных зависимостей можно установить `torch==2.7.1` и `torchvision==0.22.1` с индексом `https://download.pytorch.org/whl/cpu`.

`select_threshold.py` заново проверяет три порога на сохранённой выборке valid. `test_quality.py` считает P, R, F1 и mAP на исходном test ЛР5. `run_video.py` создаёт видео и журналы. Для повторного запуска укажите новый каталог, например `python run_video.py results/lr7_video_repeat`. `video_quality.py` проверяет 30 размеченных кадров и выполняет опыт с яркостью.

Видео и разметка уже лежат в `data/video` и `video_test`. Скрипт `extract_frames.py` заново извлекает те же кадры в PNG и применяет обработку из `preprocess.py` один раз. Для проверки с другим набором ЛР6 можно указать каталог этой лабораторной в переменной `LAB6`.

## Результаты

Видео с рамками, журналы полного прогона и графики создаются при запуске.

- `results/lr7_thresholds.json` и `results/lr7_mode.json` — выбор порога и фиксированный режим.
- `results/lr7_test.json` и `runs/lr7/test_final` — метрики и графики для оригинального теста ЛР5.
- `results/lr7_video` — `annotated.mp4`, `detections.csv`, `timings.csv` и `summary.json`. Номер кадра отсчитывается от нуля. Координаты относятся к подготовленному кадру размером 640 × 360.
- `results/lr7_video_quality.json` и `results/lr7_brightness.json` — качество на видео и сравнение яркости 0,6 / 1,0 / 1,4.
- `results/examples` — изображения для разбора. Зелёные рамки обозначают разметку, красные — предсказания.

## Источники тестового видео

Ролик собран из четырёх фрагментов, без аудио, с постоянной частотой 25 кадров/с. Вертикальный фрагмент с коррозией кадрирован. Эталонные рамки поставлены вручную по видимым границам дефектов.

| Время в тестовом видео, с | Фрагмент |
| --- | --- |
| 0–17 | CityXcape. [A Wrecked Car on the Street](https://www.pexels.com/video/a-wrecked-car-on-the-street-3974558/), исходный интервал 2–19 с |
| 17–24 | svetlana photographer. [Expert Car Repair: Fixing Bumper Scratches](https://www.pexels.com/video/expert-car-repair-fixing-bumper-scratches-33129095/), исходный интервал 1–8 с |
| 24–26,2 | Dominic Peterson. [Rusty Vintage Car Wreck Close-up](https://www.pexels.com/video/rusty-vintage-car-wreck-close-up-12892441/), весь фрагмент |
| 26,2–31,2 | [Car, Vehicle, Rotted](https://pixabay.com/videos/car-vehicle-rotted-abandoned-76929/), исходный интервал 1–6 с |
