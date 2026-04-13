"""
WasteSpotter — веб-интерфейс для детекции свалочных очагов на фото с БПЛА.

Запуск:
  streamlit run app.py
"""

from pathlib import Path
import io
import math

import streamlit as st
from PIL import Image, ExifTags

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

WEIGHTS_DEFAULT = (
    Path(__file__).resolve().parent
    / "runs" / "detect" / "wastespotter_ft" / "weights" / "best.pt"
)


# ---------------------------------------------------------------------------
# EXIF / GPS
# ---------------------------------------------------------------------------

def _to_degrees(value) -> float:
    """Конвертация EXIF GPS (degrees, minutes, seconds) → десятичные градусы."""
    d, m, s = value
    return float(d) + float(m) / 60 + float(s) / 3600


def extract_gps(image: Image.Image) -> dict | None:
    """Возвращает {'lat': float, 'lon': float, 'alt': float|None} или None."""
    try:
        exif_raw = image._getexif()
        if not exif_raw:
            return None

        exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
        gps_raw = exif.get("GPSInfo")
        if not gps_raw:
            return None

        gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_raw.items()}

        if "GPSLatitude" not in gps or "GPSLongitude" not in gps:
            return None

        lat = _to_degrees(gps["GPSLatitude"])
        lon = _to_degrees(gps["GPSLongitude"])

        if gps.get("GPSLatitudeRef") == "S":
            lat = -lat
        if gps.get("GPSLongitudeRef") == "W":
            lon = -lon

        alt = None
        if "GPSAltitude" in gps:
            try:
                alt = float(gps["GPSAltitude"])
            except Exception:
                pass

        return {"lat": lat, "lon": lon, "alt": alt}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# YOLO inference
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model(weights_path: str):
    from ultralytics import YOLO
    return YOLO(weights_path)


def run_detection(model, image: Image.Image, conf: float) -> tuple:
    """
    Возвращает (annotated_image: Image, detections: list[dict]).
    detections: [{'bbox': [x1,y1,x2,y2], 'conf': float}]
    """
    import numpy as np

    img_rgb = image.convert("RGB")
    results = model.predict(
        source=img_rgb,
        conf=conf,
        device="0",
        verbose=False,
        save=False,
    )
    r = results[0]

    # Аннотированное изображение через ultralytics plot()
    annotated = Image.fromarray(r.plot())

    detections = []
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
            "conf": round(float(box.conf[0]), 3),
        })

    return annotated, detections


# ---------------------------------------------------------------------------
# Карта
# ---------------------------------------------------------------------------

def build_map(points: list[dict]):
    """
    points: [{'name': str, 'lat': float, 'lon': float, 'count': int}]
    Возвращает folium.Map.
    """
    import folium

    center_lat = sum(p["lat"] for p in points) / len(points)
    center_lon = sum(p["lon"] for p in points) / len(points)

    m = folium.Map(location=[center_lat, center_lon], zoom_start=16)

    for p in points:
        color = "red" if p["count"] > 0 else "green"
        label = f"{p['name']}<br>{p['count']} детекций"
        if p.get("alt"):
            label += f"<br>Высота: {p['alt']:.0f} м"

        folium.Marker(
            location=[p["lat"], p["lon"]],
            popup=folium.Popup(label, max_width=200),
            tooltip=p["name"],
            icon=folium.Icon(color=color, icon="camera"),
        ).add_to(m)

    return m


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="WasteSpotter",
        page_icon="🗑",
        layout="wide",
    )

    st.title("WasteSpotter")
    st.caption("Детекция свалочных очагов на фотографиях с БПЛА")

    # Боковая панель — настройки
    with st.sidebar:
        st.header("Настройки")

        weights_path = st.text_input(
            "Веса модели",
            value=str(WEIGHTS_DEFAULT),
        )
        conf = st.slider(
            "Порог уверенности",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )

        st.divider()
        st.markdown("**Модель**: YOLO12s fine-tuned")
        st.markdown("**Датасет**: UAVVaste (772 фото)")
        st.markdown("**mAP50**: 0.721")

    # Загрузка файлов
    uploaded_files = st.file_uploader(
        "Загрузите фотографии с БПЛА",
        type=["jpg", "jpeg", "JPG", "JPEG"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Загрузите одно или несколько фото для анализа.")
        return

    # Загрузка модели
    if not Path(weights_path).exists():
        st.error(f"Файл весов не найден: {weights_path}")
        return

    model = load_model(weights_path)

    # Обработка каждого фото
    map_points = []
    summary_rows = []

    for uploaded in uploaded_files:
        image = Image.open(uploaded)
        gps = extract_gps(image)

        with st.spinner(f"Анализ {uploaded.name}..."):
            annotated, detections = run_detection(model, image, conf)

        # Карточка фото
        with st.container(border=True):
            col_title, col_badge = st.columns([4, 1])
            with col_title:
                st.subheader(uploaded.name)
            with col_badge:
                if detections:
                    st.error(f"🗑 {len(detections)} обнаружено")
                else:
                    st.success("✅ Чисто")

            col_orig, col_ann = st.columns(2)
            with col_orig:
                st.caption("Оригинал")
                st.image(image, use_container_width=True)
            with col_ann:
                st.caption("Детекции")
                st.image(annotated, use_container_width=True)

            # GPS
            if gps:
                st.caption(
                    f"📍 GPS: {gps['lat']:.6f}, {gps['lon']:.6f}"
                    + (f"  |  Высота: {gps['alt']:.0f} м" if gps["alt"] else "")
                )
            else:
                st.caption("📍 GPS: не найден в EXIF")

        # Для итоговой таблицы
        summary_rows.append({
            "Файл": uploaded.name,
            "Детекций": len(detections),
            "Макс. уверенность": max((d["conf"] for d in detections), default=0),
            "Широта": round(gps["lat"], 6) if gps else "—",
            "Долгота": round(gps["lon"], 6) if gps else "—",
        })

        if gps:
            map_points.append({
                "name": uploaded.name,
                "lat": gps["lat"],
                "lon": gps["lon"],
                "alt": gps.get("alt"),
                "count": len(detections),
            })

    # Итоговая таблица
    st.divider()
    st.subheader("Сводка")
    st.dataframe(summary_rows, use_container_width=True)

    # Карта (если есть GPS)
    if map_points:
        st.subheader("Карта")
        from streamlit_folium import st_folium
        m = build_map(map_points)
        st_folium(m, use_container_width=True, height=500)
    elif len(uploaded_files) > 1:
        st.info("GPS координаты не найдены ни в одном из загруженных фото.")


if __name__ == "__main__":
    main()
