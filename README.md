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
├── app.py                         # Запуск боевого приложения
├── train.py                       # Обучение модели YOLO26s
├── export_model.py                # Экспорт весов под текущую GPU (.onnx / .engine)
├── config.yaml                    # Единый конфиг (кроп, пороги, пути, задержка)
├── requirements.txt               # Общие зависимости
│
├── src/
│   ├── config.py                  # Загрузчик config.yaml
│   ├── capture.py                 # Захват центра экрана (DXCam / MSS)
│   ├── detector.py                # Детектор (CUDA / DirectML / CPU)
│   └── autoshot.py                # Логика триггера и горячие клавиши
│
├── tools/
│   ├── collect_gameplay.py        # Сбор скриншотов во время игры с ботами
│   ├── autolabel.py               # Авторазметка кадров в формат YOLO
│   ├── prepare_dataset.py         # Сборка train/val выборки и data.yaml
│   └── convert_masks_to_yolo.py   # Конвертер старых масок (v1) в формат YOLO
│
├── dataset/                       # Датасет для обучения (data.yaml, images/, labels/)
├── models/                        # Обученные веса (best.pt / best.onnx / best.engine)
├── assets/sounds/                 # Звуковые оповещения
└── legacy/                        # Архив первой версии на U-Net
```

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

### 1. Сбор и авторазметка кадров
1. Запустите оффлайн-тренировку (Deathmatch) **только с CT-ботами** (`bot_kick`, `mp_autoteambalance 0`, `bot_add_ct`), затем отдельно — **только с T-ботами** (`bot_add_t`).
2. Во время игры запустите сборщик кадров:
   ```bash
   python tools/collect_gameplay.py
   ```
   * `F8` — старт/пауза записи кадров
   * `F9` — переключение папки (`ct_only` / `t_only` / `mixed`)
   * `F10` — выход
3. Запустите авторазметку:
   ```bash
   python tools/autolabel.py --images_dir dataset/raw_session/ct_only --mode coco_ct
   python tools/autolabel.py --images_dir dataset/raw_session/t_only --mode coco_t
   ```
   *(Для смешанных игр после появления первой обученной модели используйте `--mode custom`.)*
4. Откройте папки в **X-AnyLabeling** (`Open Dir`, формат YOLO), пролистайте кадры клавишами `A`/`D` и поправьте неточности. Пустые кадры без врагов оставляйте с пустым `.txt` — это снижает ложные срабатывания.
5. Соберите итоговый датасет (85% `train` / 15% `val` + `dataset/data.yaml`):
   ```bash
   python tools/prepare_dataset.py
   ```

### 2. Обучение и экспорт
* **На ПК с NVIDIA GPU:**
  ```bash
  python train.py
  python export_model.py --format auto
  ```
* **На ПК с AMD GPU (рекомендуется обучение в Google Colab на T4 GPU):**
  Загрузите `dataset/` в Google Colab, обучите `yolo26s.pt` (`imgsz=640`), экспортируйте в ONNX и положите `best.pt` / `best.onnx` в папку `models/`.

---

## Боевой запуск

```bash
python app.py
```

### Горячие клавиши в игре
* **`F1`** — сохранить скриншот центра экрана в `dataset/raw_captures/`
* **`F2`** — включить / выключить постоянный режим автовыстрела
* **`F3`** — переключить цель (`CT` / `T`)
* **`F4`** — (удерживать) активный режим проверки только пока зажата клавиша
* **`F5`** — показать / скрыть окно отладки (рамки, прицел, задержка в мс)

---

## Как работает алгоритм (v2)
1. Захват центрального квадрата экрана (`640×640` на 1440p или пропорционально высоте на других мониторах).
2. Детекция игроков нейросетью **YOLO26s** (`imgsz=640`).
3. Проверка попадания центра экрана (прицела) в рамку выбранного класса врага (с небольшим настраиваемым отступом по краям для ближних/средних целей).
4. При совпадении и готовности `shoot_cooldown` выполняется клик мышью.

```