import cv2
import numpy as np
from typing import Dict, Any, List


def extract_polygon_from_bytes(image_bytes: bytes, orientation: str = "horizontal", threshold: int | None = None) -> Dict[str, Any]:
    """Extract a clean normalized [0..1] polygon from a white-cardboard pattern photo using OpenCV."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)
    blur_v = cv2.GaussianBlur(v_ch, (9, 9), 0)
    score = np.clip(blur_v.astype(np.float32) - 0.6 * s_ch.astype(np.float32), 0, 255).astype(np.uint8)

    if threshold is not None and 40 <= threshold <= 240:
        _, mask = cv2.threshold(score, threshold, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"poly": [[0, 0], [1, 0], [1, 1], [0, 1]], "fillRatio": 1.0, "pointsCount": 4}

    cnt = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(cnt)
    eps = 0.005 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)

    pts: List[List[float]] = []
    for px, py in approx:
        nx = (px - x) / float(max(1, bw))
        ny = (py - y) / float(max(1, bh))
        if orientation == "vertical" and bw > bh:
            pts.append([round(1.0 - ny, 4), round(nx, 4)])
        else:
            pts.append([round(nx, 4), round(ny, 4)])

    area = abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))) / 2.0
    return {
        "poly": pts,
        "fillRatio": round(area, 4),
        "pointsCount": len(pts),
        "aspectRatio": round(bw / float(max(1, bh)), 3),
    }
