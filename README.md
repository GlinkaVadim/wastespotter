# WasteSpotter

Система детекции свалочных очагов на аэрофотоснимках с БПЛА на основе YOLO12s.

## Результаты модели

| Метрика | Базовая (100 эп.) | Fine-tuned (200 эп.) |
|---------|-------------------|----------------------|
| mAP50 | 0.648 | **0.721** |
| mAP50-95 | 0.274 | **0.364** |
| Precision | 0.767 | **0.799** |
| Recall | 0.619 | **0.699** |

## Датасет

[UAVVaste](https://github.com/PUTvision/UAVVaste) — аэрофотоснимки мусора с БПЛА.

- 772 изображения, 3 718 аннотаций
- Один класс: `rubbish`
- Разбивка: 540 train / 116 val / 116 test
- Формат: COCO → конвертируется в YOLO
- Скачать: [Zenodo 8214061](https://zenodo.org/records/8214061)

**Авторы датасета:**
Kraft M., Piechocki M., Ptak B., Walas K.
*Autonomous, Onboard Vision-Based Trash and Litter Detection in Low Altitude Aerial Images Collected by an Unmanned Aerial Vehicle.*
Remote Sensing, 13(5), 965, 2021. https://doi.org/10.3390/rs13050965

## Структура проекта

```
wastespotter/
├── app.py                        # Веб-интерфейс (Streamlit)
├── requirements.txt
├── scripts/
│   ├── download_dataset.py       # Скачать UAVVaste с Zenodo
│   ├── explore_dataset.py        # Статистика датасета
│   ├── prepare_dataset.py        # COCO → YOLO формат
│   ├── train.py                  # Обучение YOLO12
│   ├── predict.py                # Инференс на фото
│   └── predict_ortho.py          # Инференс на ортофотопланах (GeoTIFF)
├── data/
│   ├── dataset/                  # Исходный UAVVaste датасет
│   └── yolo/                     # Датасет в YOLO формате
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       └── dataset.yaml
└── runs/
    └── detect/
        ├── wastespotter/         # Базовое обучение
        └── wastespotter_ft/      # Fine-tuned модель
            └── weights/
                └── best.pt       # Основные веса
```

## Установка

```bash
pip install -r requirements.txt
pip install streamlit streamlit-folium folium scikit-learn
```

`requirements.txt`:
```
ultralytics>=8.3.0
Pillow>=10.0.0
```

## Быстрый старт — веб-интерфейс

```bash
streamlit run app.py
```

Открыть в браузере: `http://localhost:8501`

**Возможности интерфейса:**
- Загрузка одного или нескольких фото с БПЛА
- Детекция мусора с визуализацией bbox
- Автоматическое извлечение GPS из EXIF
- Карта с отмеченными точками съёмки (красный = обнаружены очаги)
- Сводная таблица по всем загруженным снимкам

## Пошаговое воспроизведение

### 1. Скачать датасет

```bash
python scripts/download_dataset.py
```

Скачивает UAVVasteDataset.zip (~3 ГБ) с Zenodo в `data/dataset/`.

### 2. Исследовать датасет (опционально)

```bash
python scripts/explore_dataset.py
```

### 3. Подготовить данные

```bash
python scripts/prepare_dataset.py
```

Конвертирует COCO → YOLO, копирует изображения, создаёт `data/yolo/dataset.yaml`.

### 4. Обучение

```bash
# Nano — быстрая проверка
python scripts/train.py --model yolo12n --epochs 50

# Small — рекомендуемый базовый вариант
python scripts/train.py --model yolo12s --epochs 100

# Продолжить с чекпоинта
python scripts/train.py --resume runs/detect/wastespotter/weights/last.pt
```

Результаты сохраняются в `runs/detect/wastespotter/`.

### 5. Fine-tuning (для выхода на плато)

```bash
python scripts/train.py \
  --model yolo12s \
  --epochs 200 \
  --name wastespotter_ft
```

Лучшие веса: `runs/detect/wastespotter_ft/weights/best.pt`

### 6. Инференс на фото

```bash
# 20 случайных тестовых снимков
python scripts/predict.py

# Конкретное фото
python scripts/predict.py --source path/to/photo.jpg

# Вся папка с нестандартным порогом
python scripts/predict.py --source path/to/folder --conf 0.35 --n 0
```

### 7. Инференс на ортофотоплане (GeoTIFF)

```bash
python scripts/predict_ortho.py --source path/to/orthophoto.tif
```

Обрабатывает снимки любого размера через тайлинг 640×640 пкс.  
Выдаёт overview PNG и GeoJSON с координатами очагов.

## Параметры обучения

Модель: `yolo12s.pt` (pretrained COCO)

Аугментации, оптимизированные под аэросъёмку:

| Параметр | Значение | Обоснование |
|----------|----------|-------------|
| `degrees` | 45.0 | Произвольный угол поворота при съёмке сверху |
| `flipud` | 0.5 | Нет понятия "верх/низ" при вертикальном взгляде |
| `fliplr` | 0.5 | Горизонтальное отражение |
| `scale` | 0.5 | Разная высота полёта |
| `mosaic` | 1.0 | Мозаичная аугментация |
| `hsv_s` | 0.7 | Изменение насыщенности |
| `hsv_v` | 0.4 | Изменение яркости |

## Оборудование

- GPU: NVIDIA GeForce RTX 5060 (8 ГБ VRAM)
- Используемая VRAM при обучении: ~1.9 ГБ
- Время обучения 100 эпох: ~40 мин

## Планы развития

- **Собственный датасет** — разметка реальных снимков с БПЛА для обучения модели на локальных условиях съёмки (освещение, растительность, типы мусора, характерные для региона). Ожидается существенный прирост точности по сравнению с UAVVaste.

- **Поддержка ортофотопланов** — детекция свалочных очагов в масштабе ортофотоплана целиком: тайловый инференс, кластеризация детекций в очаги, экспорт результатов в GeoJSON с привязкой к реальным координатам для отображения в ГИС-системах (QGIS, ArcGIS).
