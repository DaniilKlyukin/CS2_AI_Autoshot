# CS2 AI Autoshot (v2 — YOLO26s)

Система компьютерного зрения на базе **YOLO26s** для распознавания игроков в Counter-Strike 2 и автоматического срабатывания при наведении прицела на цель.

## Ключевые особенности v2
* **Детекция вместо попиксельной сегментации:** переход с самописного U-Net на предобученную модель **YOLO26s** (оптимизирована под мелкие и далёкие цели).
* **Поддержка любых мониторов:** область захвата автоматически масштабируется пропорционально высоте экрана (`fov_crop_ratio: 0.4444` → `640×640` на 1440p, `480×480` на 1080p, `960×960` на 4K), сохраняя единый угловой масштаб врагов.
* **Автовыбор видеокарты (`weights_path: "auto"`):**
  * **NVIDIA:** использует TensorRT (`.engine`) или PyTorch CUDA FP16 (`.pt`).
  * **AMD / Intel (Windows):** использует ONNX Runtime с аппаратным ускорением **DirectML** (DirectX 12), при необходимости автоматически конвертирует `best.pt` → `best.onnx`.
  * **CPU:** резервный запуск через `CPUExecutionProvider`.
* **Быстрый захват экрана:** `DXCam` (DXGI Desktop Duplication) с автоматическим откатом на `MSS`.
* **Полный пайплайн подготовки датасета:** полуавтоматический сбор кадров из игры, авторазметка через предобученную COCO-модель и сборка выборки для обучения.

---

## Классы объектов
В разметке YOLO используются 2 класса (фон не размечается):
* `0` — **CT** (Спецназ)
* `1` — **T** (Террористы)

---

## Структура проекта

```text
├── app.py                         # Единственная точка входа (composition root)
├── config.yaml                    # Единый конфиг (кроп, пороги, пути, задержка)
├── requirements.txt               # Общие зависимости
├── pyproject.toml                 # Контракты import-linter, настройки mypy / pytest
│
├── src/
│   ├── __init__.py
│   ├── domain/                    # Чистое ядро (0 импортов UI и железа)
│   │   ├── models.py              # Датаклассы конфига, Detection, EngineStatus, …
│   │   ├── ports.py               # Protocols для всех внешних зависимостей
│   │   ├── targeting.py           # is_crosshair_on_enemy (чистая логика прицела)
│   │   └── radar_dsp.py           # compute_sector_energies, level_to_color (чистая математика)
│   │
│   ├── adapters/                  # Работа с ОС, железом, ML и файлами
│   │   ├── config_yaml.py         # load_config / save_config
│   │   ├── capture_screen.py      # Захват центра экрана (DXCam / MSS)
│   │   ├── detector_yolo.py       # Детектор YOLO26s: только инференс + create_detector
│   │   ├── debug_window_cv.py     # cv2.imshow / waitKey / destroyAllWindows
│   │   ├── input_win.py           # keyboard / mouse / ctypes GetAsyncKeyState
│   │   ├── media_store.py         # save_compact (JPG/WEBP/PNG), ImageStorePort
│   │   ├── shell_win.py           # os.startfile / subprocess.Popen
│   │   ├── sound_pygame.py        # SoundBank (Pygame)
│   │   └── audio_wasapi.py        # pyaudiowpatch loopback + callback
│   │
│   ├── application/               # Оркестрация и use cases (без UI и драйверов)
│   │   ├── autoshot_service.py    # Цикл автовыстрела (через порты + domain.targeting)
│   │   ├── radar_service.py       # Звуковой радар (через AudioLoopbackPort + domain.radar_dsp)
│   │   ├── dataset_service.py     # Авторазметка, сборка train/val, zip для Colab
│   │   ├── video_service.py       # Нарезка кадров из видео / YouTube
│   │   ├── training_service.py    # Обучение и экспорт модели (из ui.py)
│   │   └── hotkey_binder.py       # Захват клавиши + проверка дублей (из ui.py)
│   │
│   └── ui/                        # Тонкий UI-слой (Tkinter, без драйверов)
│       ├── __init__.py
│       ├── app_window.py          # Сборка ttk.Notebook, синхронизация оверлеев
│       ├── win32_helpers.py       # enable_dpi_awareness + make_clickthrough
│       ├── widgets.py             # LabeledSlider (целые / 0.01 / 0.001)
│       ├── overlays/
│       │   ├── hud_overlay.py     # Прозрачный HUD-статус
│       │   ├── box_overlay.py     # Рамки ИИ поверх игры
│       │   └── radar_overlay.py   # Круглый / полукруглый Canvas-радар
│       └── tabs/
│           ├── main_tab.py        # «Управление»
│           ├── dataset_tab.py     # «Сбор и разметка»
│           ├── video_tab.py       # «Видео»
│           ├── training_tab.py    # «Обучение»
│           ├── hotkeys_tab.py     # «Клавиши и HUD»
│           └── radar_tab.py       # «Радар»
│
├── tests/                         # Юнит-тесты domain-слоя (pytest, без CS2 и аудио)
│   ├── test_targeting.py
│   └── test_radar_dsp.py
│
├── dataset/                       # Датасет для обучения (data.yaml, images/, labels/)
├── models/                        # Обученные веса (best.pt / best.onnx / best.engine)
└── assets/sounds/                 # Звуковые оповещения
```

---

## Горячие клавиши (по умолчанию, настраиваются в UI)
* **`F1`** — сохранить разовый скриншот в `dataset/raw_session/{ct_only|t_only|mixed}`
* **`F2`** — включить / выключить постоянный режим автовыстрела
* **`F3`** — переключить цель (`CT` / `T`)
* **`F4`** — (удерживать) активная проверка и выстрел только пока зажата клавиша
* **`F5`** — показать / скрыть прозрачные рамки ИИ поверх игры
* **`F6`** — показать / скрыть прозрачный HUD-оверлей
* **`F7`** — показать / скрыть главное окно управления и настройки
* **`F8`** — старт / пауза записи кадров для датасета
* **`F9`** — переключить папку записи (`ct_only` / `t_only` / `mixed`)
* **`F10`** — включить / выключить звуковой радар 180° / 360°

---

## Установка

### 1. Общие зависимости (на любом ПК)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ускорение под вашу видеокарту
* **Для AMD / Intel (Windows, DirectML):**
  ```bash
  pip install onnxruntime-directml
  ```
  *(Убедитесь, что обычный `onnxruntime` не установлен: при конфликте выполните `pip uninstall onnxruntime -y && pip install onnxruntime-directml`.)*

* **Для NVIDIA (CUDA):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
  ```

---

## Подготовка датасета и обучение

Весь пайплайн (сбор кадров, авторазметка, сборка датасета, обучение и экспорт) доступен прямо из **`app.py`** — вкладки «Сбор и разметка», «Обучение» и «Видео». Отдельные CLI-скрипты (`train.py`, `export_model.py`, `tools/`) удалены.

### 1. Сбор и авторазметка кадров
1. Запустите `python app.py` и перейдите на вкладку **«Сбор и разметка»**.
2. Запустите оффлайн-тренировку (Deathmatch) **только с CT-ботами** (`bot_kick`, `mp_autoteambalance 0`, `bot_add_ct`), затем отдельно — **только с T-ботами** (`bot_add_t`).
3. Собирайте кадры кнопкой «Снимок сейчас» или автозаписью (`F8`). Переключайте папки (`ct_only` / `t_only` / `mixed`) кнопкой «Папка» (`F9`).
4. Запустите авторазметку — выберите папку, режим (`coco_ct` / `coco_t` / `custom`) и порог `conf`, нажмите «Запустить авторазметку».
5. Откройте папки в **X-AnyLabeling** (формат YOLO), пролистайте кадры клавишами `A`/`D` и поправьте неточности. Пустые кадры без врагов оставляйте с пустым `.txt` — это снижает ложные срабатывания.
6. Соберите итоговый датасет (85% `train` / 15% `val` + `dataset/data.yaml`) кнопкой «Собрать финальный датасет».

### 2. Обучение и экспорт
* **На ПК с NVIDIA GPU:** во вкладке «Обучение» укажите базовую модель, эпохи и batch, нажмите «Запустить обучение локально». Лучшие веса скопируются в `models/best.pt`. Затем нажмите «Экспортировать и перезагрузить модель» для ONNX/TensorRT.
* **На ПК с AMD GPU (рекомендуется обучение в Google Colab на T4 GPU):** нажмите «Сделать dataset.zip для Colab», загрузите архив в Google Colab, обучите `yolo26s.pt` (`imgsz=640`), экспортируйте в ONNX и положите `best.pt` / `best.onnx` в папку `models/`.

---

## Боевой запуск

```bash
python app.py
```

## Как работает алгоритм (v2)
1. Захват центрального квадрата экрана (`640×640` на 1440p или пропорционально высоте на других мониторах).
2. Детекция игроков нейросетью **YOLO26s** (`imgsz=640`).
3. Проверка попадания центра экрана (прицела) в рамку выбранного класса врага (с небольшим настраиваемым отступом по краям для ближних/средних целей).
4. При совпадении и готовности `shoot_cooldown` выполняется клик мышью.