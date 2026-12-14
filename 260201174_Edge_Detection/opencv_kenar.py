"""Çıktı 1: OpenCV ile kenar algılama (cv2.GaussianBlur + cv2.Canny).

Örnek:
    python opencv_kenar.py assets/astronaut.png opencv_canny.png --sigma 1.2 --alt 73.44 --ust 183.6
Eşikler OpenCV biriminde. Projedeki 0,072 / 0,18 eşikleri 255 × 4 = 1020 ile çarpılınca
73,44 / 183,6 olur.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

THRESHOLD_SCALE = 255 * 4


def read_gray(path):
    """Türkçe karakterli yollarda da çalışması için dosyayı bayt olarak oku."""
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Görsel okunamadı: {path}")
    return image


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG oluşturulamadı.")
    data.tofile(str(path))


def gauss_canny(image, sigma, low, high):
    """(yumuşatılmış, kenar) döndürür; kenar haritası bool."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0 else image.copy()
    edges = cv2.Canny(blurred, low, high, apertureSize=3, L2gradient=True)
    return blurred, edges != 0


def main():
    parser = argparse.ArgumentParser(description="OpenCV ile Gauss + Canny kenar algılama.")
    parser.add_argument("girdi", type=Path)
    parser.add_argument("cikti", type=Path)
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--alt", type=float, default=0.072 * THRESHOLD_SCALE)
    parser.add_argument("--ust", type=float, default=0.18 * THRESHOLD_SCALE)
    args = parser.parse_args()
    try:
        _, edges = gauss_canny(read_gray(args.girdi), args.sigma, args.alt, args.ust)
        write_png(args.cikti, edges.astype(np.uint8) * 255)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"Hata: {exc}\n")
    print(f"OpenCV {cv2.__version__} · {int(edges.sum()):,} kenar pikseli · {args.cikti}")


if __name__ == "__main__":
    main()
