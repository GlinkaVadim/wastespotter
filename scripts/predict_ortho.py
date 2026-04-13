"""
Detect waste on a large orthophoto using tiled YOLO inference.

Reads the GeoTIFF in small windows (no RAM spike), runs YOLO on each tile,
merges detections with NMS, filters by minimum physical area, saves:
  - A downscaled overview PNG with bounding boxes
  - A GeoJSON file with detection coordinates (if georeference is available)

Usage:
  python scripts/predict_ortho.py --source D:/claude_test/geotif/image.tif
  python scripts/predict_ortho.py --source D:/claude_test/geotif/image.tif --conf 0.35 --min-area 2.0
  python scripts/predict_ortho.py --source D:/claude_test/geotif/image.tif --tile-size 640 --overlap 128
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

BEST_WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / "runs" / "detect" / "wastespotter_ft" / "weights" / "best.pt"
)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "runs" / "ortho"

# Downscale factor for the overview PNG (1/SCALE of original)
OVERVIEW_MAX_PX = 8192  # longest side of output PNG


# ---------------------------------------------------------------------------
# Georeference helpers
# ---------------------------------------------------------------------------

def _parse_tfwx(tfwx_path: Path):
    """Parse a .tfwx world file (European comma-decimal format) → affine tuple."""
    try:
        text = tfwx_path.read_text(encoding="utf-8")
        # Replace European decimal comma with dot
        text = text.replace(",", ".")
        vals = [float(x) for x in text.split() if x]
        if len(vals) >= 6:
            # tfwx order: pixel_x_size, rot_x, rot_y, pixel_y_size, origin_x, origin_y
            return vals  # [psx, rx, ry, psy, ox, oy]
    except Exception:
        pass
    return None


def _pixel_to_geo(col: float, row: float, affine):
    """Convert pixel col/row to (lon, lat) using a 6-element affine tuple."""
    psx, rx, ry, psy, ox, oy = affine
    lon = ox + col * psx + row * rx
    lat = oy + col * ry + row * psy
    return lon, lat


def _pixel_size_meters(affine) -> float:
    """
    Return approximate ground pixel size in meters.
    Uses the latitude from the affine origin to account for longitude compression.
    """
    psx_deg, _, _, psy_deg, ox_deg, oy_deg = affine
    lat_rad = math.radians(abs(oy_deg))
    # meters per degree
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(lat_rad)
    px_m = abs(psx_deg) * m_per_deg_lon
    py_m = abs(psy_deg) * m_per_deg_lat
    return (px_m + py_m) / 2.0


def _load_affine(tif_path: Path):
    """
    Try to get a valid geographic affine transform.
    Prefer .tfwx sidecar (drone software often writes a better one) over embedded.
    Returns 6-element list or None.
    """
    tfwx = tif_path.with_suffix(".tfwx")
    if tfwx.exists():
        vals = _parse_tfwx(tfwx)
        if vals:
            ox, oy = vals[4], vals[5]
            # Sanity: lon in [-180,180], lat in [-90,90]
            if -180 <= ox <= 180 and -90 <= oy <= 90:
                return vals

    # Try rasterio embedded transform
    try:
        import rasterio
        with rasterio.open(tif_path) as src:
            t = src.transform
            psx, psy = t.a, t.e
            ox, oy = t.c, t.f
            if -180 <= ox <= 180 and -90 <= oy <= 90:
                return [psx, t.b, t.d, psy, ox, oy]
    except Exception:
        pass

    return None


# ---------------------------------------------------------------------------
# NMS
# ---------------------------------------------------------------------------

def nms(boxes: list, iou_thr: float = 0.5) -> list:
    """boxes: list of [x1, y1, x2, y2, conf, cls]. Returns filtered list."""
    if not boxes:
        return []
    arr = np.array(boxes, dtype=np.float32)
    x1, y1, x2, y2, scores = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return [boxes[i] for i in keep]


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def predict_ortho(
    source: Path,
    weights: Path,
    output_dir: Path,
    conf: float,
    tile_size: int,
    overlap: int,
    min_area_m2: float,
    cluster_eps_m: float,
    min_detections: int,
):
    import rasterio
    from rasterio.windows import Window
    from ultralytics import YOLO
    from PIL import Image, ImageDraw, ImageFont

    if not weights.exists():
        print(f"Weights not found: {weights}")
        print("Run  python scripts/train.py  first.")
        return

    if not source.exists():
        print(f"Source not found: {source}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source        : {source}")
    print(f"Weights       : {weights}")
    print(f"Conf          : {conf}")
    print(f"Cluster eps   : {cluster_eps_m} m  (min detections: {min_detections})")
    print(f"Min dump area : {min_area_m2} m²")
    print(f"Tile          : {tile_size}px  overlap: {overlap}px")
    print()

    affine = _load_affine(source)
    px_m = None
    if affine:
        px_m = _pixel_size_meters(affine)
        min_area_px = min_area_m2 / (px_m ** 2)
        print(f"Georeference : lon={affine[4]:.6f}, lat={affine[5]:.6f}")
        print(f"Pixel size   : {px_m*100:.2f} cm/px")
        print(f"Min bbox area: {min_area_m2} m² = {min_area_px:.0f} px²"
              f"  (≈ {math.sqrt(min_area_px):.0f}×{math.sqrt(min_area_px):.0f} px)")
    else:
        min_area_px = None
        print("Georeference : not found — GeoJSON will use pixel coordinates")
        print("Min area filter skipped (no pixel size info)")
    print()

    model = YOLO(str(weights))

    step = tile_size - overlap
    all_boxes = []  # [x1, y1, x2, y2, conf, cls]

    with rasterio.open(source) as src:
        img_w, img_h = src.width, src.height
        bands = min(src.count, 3)

        # Number of tiles
        cols = list(range(0, img_w, step))
        rows = list(range(0, img_h, step))
        total = len(cols) * len(rows)

        print(f"Image   : {img_w} x {img_h} px")
        print(f"Tiles   : {len(cols)} x {len(rows)} = {total} total")
        print()

        t0 = time.time()
        processed = 0

        for ty in rows:
            for tx in cols:
                win_w = min(tile_size, img_w - tx)
                win_h = min(tile_size, img_h - ty)
                window = Window(tx, ty, win_w, win_h)

                # Read tile (bands, h, w)
                data = src.read(list(range(1, bands + 1)), window=window)

                # Pad to square tile if edge tile
                if win_w < tile_size or win_h < tile_size:
                    pad = np.zeros((bands, tile_size, tile_size), dtype=data.dtype)
                    pad[:, :win_h, :win_w] = data
                    data = pad

                # HWC for PIL
                img_arr = data.transpose(1, 2, 0)
                if bands == 1:
                    img_arr = np.repeat(img_arr, 3, axis=2)
                pil_img = Image.fromarray(img_arr.astype(np.uint8))

                results = model.predict(pil_img, conf=conf, verbose=False)

                for r in results:
                    for box in r.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                        # Skip boxes that touch the padding area of edge tiles
                        if bx2 > win_w or by2 > win_h:
                            continue
                        all_boxes.append([
                            tx + bx1, ty + by1, tx + bx2, ty + by2,
                            float(box.conf[0]), int(box.cls[0]),
                        ])

                processed += 1
                if processed % 100 == 0 or processed == total:
                    elapsed = time.time() - t0
                    pct = processed / total * 100
                    eta = elapsed / processed * (total - processed)
                    print(f"  [{processed:>4}/{total}]  {pct:5.1f}%  "
                          f"det so far: {len(all_boxes):>5}  "
                          f"ETA: {eta:.0f}s", end="\r")

    print()
    print(f"\nRaw detections  : {len(all_boxes)}")

    # NMS across all tiles
    boxes_nms = nms(all_boxes, iou_thr=0.5)
    print(f"After NMS       : {len(boxes_nms)}")

    # -----------------------------------------------------------------------
    # Cluster individual detections → dump sites
    # Individual YOLO detections are small items (bottles, bags).
    # A dump site is a cluster of such items covering >= min_area_m2.
    # -----------------------------------------------------------------------
    from sklearn.cluster import DBSCAN

    # Centroid coordinates of each detection (pixels)
    centroids = np.array([
        [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        for b in boxes_nms
    ], dtype=np.float32)

    # DBSCAN eps in pixels
    eps_px = cluster_eps_m / px_m if px_m else cluster_eps_m
    labels = DBSCAN(eps=eps_px, min_samples=min_detections).fit_predict(centroids)

    # Build cluster records
    dump_sites = []
    for lbl in set(labels):
        if lbl == -1:
            continue  # noise
        members = [boxes_nms[i] for i, l in enumerate(labels) if l == lbl]
        cx1 = min(b[0] for b in members)
        cy1 = min(b[1] for b in members)
        cx2 = max(b[2] for b in members)
        cy2 = max(b[3] for b in members)
        area_px = (cx2 - cx1) * (cy2 - cy1)
        area_m2_val = area_px * px_m ** 2 if px_m else None
        avg_conf = sum(b[4] for b in members) / len(members)
        dump_sites.append({
            "bbox": [cx1, cy1, cx2, cy2],
            "count": len(members),
            "avg_conf": avg_conf,
            "area_m2": area_m2_val,
        })

    # Filter by minimum area
    if min_area_m2 > 0 and px_m:
        dump_sites = [d for d in dump_sites if d["area_m2"] >= min_area_m2]

    # Sort by area descending
    dump_sites.sort(key=lambda d: d["area_m2"] or 0, reverse=True)

    print(f"Clusters (dump sites) found : {len(dump_sites) + sum(1 for l in labels if l == -1)} raw")
    print(f"After area filter ({min_area_m2} m²) : {len(dump_sites)} dump sites")
    if dump_sites:
        areas = [d["area_m2"] for d in dump_sites if d["area_m2"]]
        print(f"  Largest : {max(areas):.1f} m²   Smallest : {min(areas):.2f} m²")
    print()

    # -----------------------------------------------------------------------
    # Save GeoJSON  (one polygon per dump site)
    # -----------------------------------------------------------------------
    geojson_path = output_dir / (source.stem + "_dump_sites.geojson")
    features = []
    for d in dump_sites:
        x1, y1, x2, y2 = d["bbox"]
        # Bounding-box polygon corners
        if affine:
            def p2g(c, r):
                return list(_pixel_to_geo(c, r, affine))
            ring = [p2g(x1, y1), p2g(x2, y1), p2g(x2, y2), p2g(x1, y2), p2g(x1, y1)]
            cx_lon, cx_lat = _pixel_to_geo((x1 + x2) / 2, (y1 + y2) / 2, affine)
        else:
            ring = [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
            cx_lon, cx_lat = (x1 + x2) / 2, (y1 + y2) / 2

        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "area_m2": round(d["area_m2"], 2) if d["area_m2"] else None,
                "item_count": d["count"],
                "avg_confidence": round(d["avg_conf"], 3),
                "center_lon": round(cx_lon, 7),
                "center_lat": round(cx_lat, 7),
            },
        })

    geojson = {"type": "FeatureCollection", "features": features}
    geojson_path.write_text(json.dumps(geojson, ensure_ascii=False, indent=2))
    print(f"GeoJSON saved   : {geojson_path}")

    # -----------------------------------------------------------------------
    # Save overview PNG  (red rectangles for each dump site)
    # -----------------------------------------------------------------------
    scale = min(OVERVIEW_MAX_PX / img_w, OVERVIEW_MAX_PX / img_h, 1.0)
    ov_w = int(img_w * scale)
    ov_h = int(img_h * scale)

    print(f"\nBuilding overview PNG ({ov_w}x{ov_h} px, scale 1/{1/scale:.0f}) ...")

    with rasterio.open(source) as src:
        data = src.read(
            list(range(1, min(src.count, 3) + 1)),
            out_shape=(min(src.count, 3), ov_h, ov_w),
            resampling=rasterio.enums.Resampling.average,
        )

    overview = Image.fromarray(data.transpose(1, 2, 0).astype(np.uint8))
    draw = ImageDraw.Draw(overview)

    for d in dump_sites:
        x1, y1, x2, y2 = d["bbox"]
        sx1, sy1 = int(x1 * scale), int(y1 * scale)
        sx2, sy2 = int(x2 * scale), int(y2 * scale)
        # Ensure visible even at low scale
        if sx2 - sx1 < 5:
            pad = (5 - (sx2 - sx1)) // 2
            sx1 -= pad; sx2 += pad
        if sy2 - sy1 < 5:
            pad = (5 - (sy2 - sy1)) // 2
            sy1 -= pad; sy2 += pad
        draw.rectangle([sx1, sy1, sx2, sy2], outline=(255, 0, 0), width=3)

    overview_path = output_dir / (source.stem + "_overview.png")
    overview.save(overview_path)
    print(f"Overview PNG    : {overview_path}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s  |  {len(dump_sites)} dump sites (>= {min_area_m2} m²)")
    print(f"Output dir      : {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Detect waste on large orthophoto with tiled YOLO inference."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to GeoTIFF orthophoto",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=BEST_WEIGHTS,
        help="Path to model weights (default: wastespotter_ft/best.pt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=640,
        help="Tile size in pixels (default: 640)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=128,
        help="Tile overlap in pixels (default: 128)",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=2.0,
        help="Minimum dump site area in square meters (default: 2.0)",
    )
    parser.add_argument(
        "--cluster-eps",
        type=float,
        default=3.0,
        help="Max distance between detections to form a cluster, meters (default: 3.0)",
    )
    parser.add_argument(
        "--min-detections",
        type=int,
        default=3,
        help="Minimum number of detections to form a dump site cluster (default: 3)",
    )
    args = parser.parse_args()

    predict_ortho(
        source=args.source,
        weights=args.weights,
        output_dir=args.output,
        conf=args.conf,
        tile_size=args.tile_size,
        overlap=args.overlap,
        min_area_m2=args.min_area,
        cluster_eps_m=args.cluster_eps,
        min_detections=args.min_detections,
    )


if __name__ == "__main__":
    main()
