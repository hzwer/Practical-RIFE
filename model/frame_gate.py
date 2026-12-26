"""Decoded RGB gate. Cut thresholds are experimental; uncertain pairs use RIFE."""
import cv2
import numpy as np

def classify(a, b):
    if (a.dtype != np.uint8 or b.dtype != np.uint8 or a.shape != b.shape
            or a.ndim != 3 or a.shape[2] != 3):
        raise ValueError("equal decoded RGB uint8 frames required")
    if cv2.norm(a, b, cv2.NORM_INF) == 0:
        return {"action": "exact_duplicate"}
    h, w = a.shape[:2]
    scale = min(1., 128 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    x = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    y = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    distances = []
    for channel in range(3):
        hx = cv2.calcHist([x], [channel], None, [32], [0, 256]).ravel()
        hy = cv2.calcHist([y], [channel], None, [32], [0, 256]).ravel()
        hx /= max(float(hx.sum()), 1)
        hy /= max(float(hy.sum()), 1)
        distances.append(float(np.abs(hx - hy).sum() / 2))
    if np.mean(distances) < .65:
        return {"action": "interpolate"}
    def edges(image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8)).ravel()
    ex, ey = edges(x), edges(y)
    if np.mean(ex * ex) < 1 or np.mean(ey * ey) < 1:
        return {"action": "interpolate"}
    ex -= ex.mean()
    ey -= ey.mean()
    correlation = np.dot(ex, ey) / max(float(np.linalg.norm(ex) * np.linalg.norm(ey)), 1e-12)
    if correlation > .10:
        return {"action": "interpolate"}
    difference = cv2.absdiff(a, b).max(axis=2)
    pad_h, pad_w = (-h) % 16, (-w) % 16
    padded = cv2.copyMakeBorder(difference, 0, pad_h, 0, pad_w,
                               cv2.BORDER_CONSTANT, value=0)
    maxima = padded.reshape((h+pad_h)//16, 16, (w+pad_w)//16, 16).max(axis=(1, 3))
    action = "confirmed_cut_candidate" if np.mean(maxima > 2) >= .90 else "interpolate"
    return {"action": action}
