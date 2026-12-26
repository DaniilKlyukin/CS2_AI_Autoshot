#  AI TargetAssist (v2 — YOLO26s, чистая архитектура)

Система компьютерного зрения на базе **YOLO26s** для распознавания игроков в Counter-Strike 2 и автоматического срабатывания при наведении прицела на цель.

Проект переписан на многослойную архитектуру: чистое ядро (`domain`), адаптеры ОС/железа/ML (`adapters`), сценарии использования (`application`) и тонкий Tkinter-UI (`ui`). Единственная точка входа — `app.py`.

## Ключевые особенности v2

* **Чистая архитектура:** `src/domain` не зависит от UI, драйверов и ML-библиотек (проверяется `importlinter`). Взаимодействие через протоколы (`ports.py`).
* **Детекция YOLO26s:** переход с сегментации на объектную детекцию 2 класса (CT / T). Оптимизирована под мелкие и далёкие цели (`imgsz=640`).
* **Автовыбор бэкенда детектора (`weights_path: "auto"`):**
  * **NVIDIA CUDA:** TensorRT (`.engine`) → PyTorch CUDA FP16 (`.pt`).
  * **AMD / Intel (Windows):** ONNX Runtime с **DirectML** (DirectX 12); при отсутствии `best.onnx` автоматически конвертирует `best.pt` → `best.onnx`.
  * **CPU:** резерв через `CPUExecutionProvider`.
* **Быстрый захват экрана:** `DXCam` (DXGI Desktop Duplication) с автоматическим откатом на `MSS`. Размер центрального кропа вычисляется пропорционально высоте экрана (`fov_crop_ratio = 0.4444` → `640×640` на 1440p, `480×480` на 1080p, `960×960` на 4K).
* **Прицел и хитбокс:** центр экрана `(crop_size / 2, crop_size / 2)` всегда совпадает с прицелом. Для крупных целей бокс сужается по краям (`hitbox_shrink_x/y`), для мелких (`w < min_width_for_shrink`) проверяется полный прямоугольник. Режимы зоны прицела: `torso`, `head`, `full`.
* **Аим-ассистент:** плавное подведение прицела к ближайшей цели в радиусе FOV (`focus_zone: head/torso`, сглаживание `smooth`, коэффициент `speed_scale`).
* **Звуковой радар 180°/360°:** WASAPI Loopback (PyAudioWPatch) + чистый DSP (`radar_dsp.py`). Определяет сектор выстрела/шагов, форма `circle` / `semicircle`, поддержка 5.1 / 7.1.
* **Полный пайплайн датасета:** сбор кадров (`F8`), авторазметка (`yolo26l.pt` COCO или своя модель), сборка `train/val` (85/15), архив `dataset.zip` для Google Colab, обучение и экспорт (ONNX/TensorRT) прямо из UI.
* **Нарезка кадров из видео / YouTube:** через FFmpeg (аппаратное декодирование) или OpenCV, с авторазметкой и фильтром дублей.
* **Оверлеи:** прозрачный HUD-статус, рамки ИИ поверх игры, круглый / полукруглый Canvas-радар.
* **Горячие клавиши:** F1–F10 (настраиваются в UI).

---

## Классы объектов

В разметке YOLO используются 2 класса (фон не размечается):

| Индекс | Класс |
|--------|-------|
| `0` | **CT** (Контр-террористы) |
| `1` | **T** (Террористы) |

---

## Структура проекта

```text
TargetAssist/
├── app.py                         # Единственная точка входа (composition root, Tkinter UI)
├── config.yaml                    # Единый конфиг (генерируется при первом запуске, если отсутствует)
├── requirements.txt               # Общие зависимости
├── pyproject.toml                 # Контракты import-linter, mypy, pytest
│
├── src/
│   ├── __init__.py
│   ├── domain/                    # Чистое ядро (0 импортов UI, адаптеров, драйверов)
│   │   ├── models.py              # Датаклассы конфига, Detection, EngineStatus, RadarSnapshot
│   │   ├── ports.py               # Protocols для всех внешних зависимостей
│   │   ├── targeting.py           # is_center_on_target (чистая логика прицела)
│   │   ├── focusing.py              # select_target, compute_focus_step (аим-ассистент)
│   │   └── radar_dsp.py           # compute_sector_energies, level_to_color (чистая математика)
│   │
│   ├── adapters/                  # Работа с ОС, железом, ML и файлами
│   │   ├── config_yaml.py         # load_config / save_config (AppConfig <-> YAML)
│   │   ├── capture_screen.py      # Захват центра экрана (DXCam / MSS fallback)
│   │   ├── detector_yolo.py       # Детектор YOLO26s: ONNX / TensorRT / PyTorch, create_yolo_detector
│   │   ├── debug_window_cv.py     # cv2.imshow / waitKey / destroyAllWindows (неблокирующий)
│   │   ├── input_win.py           # keyboard / mouse / ctypes GetAsyncKeyState, SendInput
│   │   ├── media_store.py         # save_compact (JPG/WEBP/PNG), save_compact_bgr, download_video, crop_center_square
│   │   ├── shell_win.py           # os.startfile / subprocess.Popen
│   │   ├── sound_pygame.py        # SoundBank (Pygame, безопасно пропускает отсутствующие файлы)
│   │   └── audio_wasapi.py        # pyaudiowpatch loopback + callback
│   │
│   ├── application/               # Оркестрация и use cases (без UI и драйверов)
│   │   ├── assist_service.py    # Цикл автовыстрела, запись кадров, горячие клавиши
│   │   ├── radar_service.py       # Звуковой радар (через AudioLoopbackPort + domain.radar_dsp)
│   │   ├── dataset_service.py     # Авторазметка, сборка train/val, zip для Colab
│   │   ├── video_service.py       # Нарезка кадров из видео / YouTube (FFmpeg / OpenCV)
│   │   ├── training_service.py    # Обучение и экспорт модели (YOLO)
│   │   └── hotkey_binder.py       # Захват клавиши + проверка дублей
│   │
│   └── ui/                        # Тонкий UI-слой (Tkinter, без драйверов)
│       ├── app_window.py          # Сборка ttk.Notebook, синхронизация оверлеев
│       ├── win32_helpers.py       # enable_dpi_awareness + make_clickthrough
│       ├── widgets.py             # LabeledSlider (целые / 0.01 / 0.001)
│       ├── overlays/
│       │   ├── hud_overlay.py     # Прозрачный HUD-статус
│       │   ├── box_overlay.py     # Рамки ИИ поверх игры (clickthrough)
│       │   └── radar_overlay.py   # Круглый / полукруглый Canvas-радар
│       └── tabs/
│           ├── main_tab.py        # «Управление»
│           ├── dataset_tab.py     # «Сбор и разметка»
│           ├── video_tab.py       # «Видео»
│           ├── training_tab.py    # «Обучение»
│           ├── hotkeys_tab.py     # «Клавиши и HUD»
│           └── radar_tab.py       # «Радар»
│
├── tests/                         # Юнит-тесты domain-слоя (pytest, без  и аудио)
│   ├── test_targeting.py
│   └── test_radar_dsp.py
│
├── dataset/
│   ├── data.yaml                  # Конфиг датасета для Ultralytics (0: CT, 1: T)
│   ├── raw_captures/              # Разовые скриншоты (F1)
│   └── raw_session/{ct_only,t_only,mixed}/{images,labels}  # Запись кадров (F8)
│
├── models/                        # Обученные веса (best.pt / best.onnx / best.engine)
├── assets/sounds/                 # Звуковые оповещения (.mp3 / .wav)
├── runs/                          # Артефакты обучения Ultralytics
└── legacy/                        # Архив старого кода (не трогать, не импортировать)
```

---

## Горячие клавиши (по умолчанию, настраиваются в UI «Клавиши и HUD»)

| Клавиша | Действие |
|---------|----------|
| `F1` | Сохранить разовый скриншот в `dataset/raw_session/{ct_only|t_only|mixed}/images` |
| `F2` | Включить / выключить постоянный режим автовыстрела |
| `F3` | Переключить цель (`CT` → `T` → `выкл` → ...) |
| `F4` | Триггер по удержанию: проверка и выстрел только пока зажата клавиша |
| `F5` | Показать / скрыть отладочное окно с рамками ИИ (`cv2.imshow`) |
| `F6` | Показать / скрыть прозрачный HUD-оверлей |
| `F7` | Показать / скрыть главное окно управления |
| `F8` | Старт / пауза записи кадров для датасета |
| `F9` | Переключить папку записи (`ct_only` / `t_only` / `mixed`) |
| `F10` | Включить / выключить звуковой радар |

---

## Установка

### 1. Общие зависимости (на любом ПК)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ускорение под вашу видеокарту

**Для AMD / Intel (Windows, DirectML):**
```bash
pip install onnxruntime-directml
```
*(При конфликте с обычным `onnxruntime`: `pip uninstall onnxruntime -y && pip install onnxruntime-directml`.)*

**Для NVIDIA (CUDA):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
```
TensorRT (`.engine`) требует установленного `tensorrt` и доступен только на NVIDIA с CUDA.

---

## Конфигурация (`config.yaml`)

Конфиг хранится в `config.yaml` и читается через `src/config.py` → `src/adapters/config_yaml.py`. Если файла нет, он создаётся автоматически со значениями по умолчанию при запуске `app.py`.

Пример `config.yaml`:

```yaml
capture:
  fov_crop_ratio: 0.4444
  fixed_crop_size: null
  use_dxcam: true
  raw_captures_dir: dataset/raw_captures

model:
  weights_path: auto
  img_size: 640
  conf_threshold: 0.45
  iou_threshold: 0.45

autoshot:
  activate_cooldown: 0.12
  key_press_delay: 0.45
  hitbox_shrink_x: 0.12
  hitbox_shrink_y: 0.04
  min_width_for_shrink: 18
  focus_zone: torso
  stop_on_move: false
  confirm_frames: 2
  default_target_class: 0
  sounds_dir: assets/sounds

aim:
  enabled: false
  scan_radius: 150
  smooth: 0.25
  speed_scale: 1.0
  focus_zone: head
  auto_activate: true

recorder:
  output_dir: dataset/raw_session
  mode: ct
  interval_sec: 1.0
  smart_only_detected: true
  save_labels_on_record: true
  image_format: jpg
  image_quality: 92

hotkeys:
  screenshot: f1
  toggle_assist: f2
  switch_enemy: f3
  hold_activate: f4
  toggle_debug: f5
  toggle_hud: f6
  toggle_panel: f7
  toggle_record: f8
  switch_record_mode: f9
  toggle_radar: f10

ui:
  hud_visible: true
  hud_x: 20
  hud_y: 20
  hud_opacity: 0.85
  x_anylabeling_path: ""

sound_radar:
  enabled: true
  shape_mode: auto
  size: 200
  sectors: 8
  sensitivity: 2.5
  noise_floor: 0.008
  decay: 0.84
  opacity: 0.85
  ignore_own_shots: true
  own_shot_mute_ms: 250
  x: 20
  y: 260

train:
  data_yaml: dataset/data.yaml
  base_model: yolo26s.pt
  epochs: 120
  batch: 16
  project: runs/cs_detect
  name: yolo26s_640
```

Все параметры также правируются через вкладки UI («Клавиши и HUD», «Радар», «Обучение» и др.) и сохраняются в `config.yaml` при закрытии окна.

---

## Быстрый запуск

```bash
python app.py
```

Как работает алгоритм:
1. Захват центрального квадрата экрана (`640×640` на 1440p или пропорционально высоте на других мониторах).
2. Детекция игроков нейросетью **YOLO26s** (`imgsz=640`).
3. Проверка попадания центра экрана (прицела) в рамку выбранного класса врага (с настраиваемым отступом по краям для ближних/средних целей).
4. При совпадении и готовности `activate_cooldown` выполняется клик левой кнопкой мыши.
5. При включённом аим-ассистенте (`aim.enabled`) прицел плавно подводится к ближайшей цели в радиусе FOV.

---

## Подготовка датасета и обучение (внутри app.py)

Отдельные CLI-скрипты (`train.py`, `export_model.py`, `tools/`) удалены — весь пайплайн доступен из вкладок UI.

### 1. Сбор и авторазметка кадров (вкладка «Сбор и разметка»)

1. Запустите `python app.py` и перейдите на вкладку **«Сбор и разметка»**.
2. Запустите оффлайн-тренировку (Deathmatch) **только с CT-ботами** (`bot_kick`, `mp_autoteambalance 0`, `bot_add_ct`), затем отдельно — **только с T-ботами** (`bot_add_t`).
3. Собирайте кадры кнопкой «Снимок сейчас» (`F1`) или автозаписью (`F8`). Переключайте папки (`ct_only` / `t_only` / `mixed`) кнопкой «Папка» (`F9`).
4. Запустите авторазметку — выберите папку, режим (`coco_ct` / `coco_t` / `custom`) и порог `conf`, нажмите «Запустить авторазметку».
   * `coco_ct` / `coco_t` — через предобученную `yolo26l.pt` (COCO), жёстко класс 0 или 1.
   * `custom` — через вашу модель `models/best.pt`.
5. Откройте папки в **X-AnyLabeling** (формат YOLO), пролистайте кадры клавишами `A`/`D` и поправьте неточности. Пустые кадры без врагов оставляйте с пустым `.txt` — это снижает ложные срабатывания.
6. Соберите итоговый датасет (85% `train` / 15% `val` + `dataset/data.yaml`) кнопкой «Собрать финальный датасет».

### 2. Обучение и экспорт (вкладка «Обучение»)

* **На ПК с NVIDIA GPU:** укажите базовую модель (`yolo26s.pt`), эпохи и batch, нажмите «Запустить обучение локально». Лучшие веса скопируются в `models/best.pt`. Затем нажмите «Экспортировать и перезагрузить модель» для ONNX/TensorRT.
* **На ПК с AMD GPU (рекомендуется обучение в Google Colab на T4 GPU):** нажмите «Сделать dataset.zip для Colab», загрузите архив в Google Colab, обучите `yolo26s.pt` (`imgsz=640`), экспортируйте в ONNX и положите `best.pt` / `best.onnx` в папку `models/`.

Аугментации при обучении: `fliplr=0.5`, `flipud=0.0`, `degrees=0.0` (персонажи в  всегда вертикальны), `mosaic=1.0`, `mixup=0.1`, `scale=0.5`, цветовые сдвиги `hsv_*`.

---

## Нарезка кадров из видео / YouTube (вкладка «Видео»)

Позволяет вырезать центральные квадраты из видеофайла или ссылки YouTube:
* Декодирование через FFmpeg (аппаратное ускорение) или OpenCV.
* Фильтр дублей по порогу отличия (`min_diff`).
* Оставлять только кадры с игроками (`only_with_players`) с долей негативов (`neg_ratio`).
* Авторазметка自己的 моделью или `yolo26l.pt`.
* Для YouTube требуется `yt-dlp` и файл `cookies.txt` (экспорт из окна Инкогнито браузера).

---

## Звуковой радар (вкладка «Радар»)

WASAPI Loopback захватывает системный вывод, DSP (`radar_dsp.py`) считает энергию по секторам:
* Форма `circle` / `semicircle` (авто: при наличии реального surround — `circle`, иначе `semicircle`).
* Поддержка 5.1 / 7.1 (задние каналы) и стерео (панорама).
* Глушит собственные выстрелы на `own_shot_mute_ms` мс.
* Отрисовка через `radar_overlay.py` (Canvas) и HUD.

---

## Тесты

Юнит-тесты domain-слоя (без , аудио и драйверов):

```bash
pytest
```

Покрывают `is_center_on_target` (`tests/test_targeting.py`) и `compute_sector_energies` / `level_to_color` (`tests/test_radar_dsp.py`).

---

## Ограничения и безопасность

* Работает строго на уровне компьютерного зрения и эмуляции ввода — без чтения памяти игры и без внедрения в процесс .
* `dxcam.grab()` может возвращать `None`, если кадр не изменился — всегда есть откат на `mss` (`src/adapters/capture_screen.py`).
* Отсутствие аудиофайлов в `assets/sounds/` не приводит к падению (`SoundBank` безопасно пропускает Missing файлы).
* Не используйте блокирующий `matplotlib.pyplot.show()` в основном цикле — для дебага `cv2.imshow` + `cv2.waitKey(1)` (`src/adapters/debug_window_cv.py`).
