"""Klasik, yerel eşikli ve OpenCV tabanlı kenar algılama yöntemleri."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

import opencv_kenar

LOCAL = "Yerel Scharr"
OPENCV_CANNY = "OpenCV Canny"
METHODS = ("Sobel", "Prewitt", "Canny", LOCAL)
AVAILABLE_METHODS = (*METHODS, OPENCV_CANNY)
THINNED_METHODS = ("Canny", LOCAL)
DUAL_THRESHOLD_METHODS = (*THINNED_METHODS, OPENCV_CANNY)
DERIVATIVE = (-1.0, 0.0, 1.0)
SOBEL_SMOOTH = (0.25, 0.50, 0.25)
PREWITT_SMOOTH = (1.0 / 3.0,) * 3
SCHARR_SMOOTH = (3 / 16, 10 / 16, 3 / 16)
# Üst eşik, gradyan gürültüsünün standart sapmasının bu katı olur.
# Değer deney.py ile ayrılmış sahnede seçilir; seçilen değer ozet.json'a yazılır.
LOCAL_NOISE_GAIN = 4.5
LOCAL_LOW_RATIO = 0.4
NOISE_WINDOW = 11
MAD_TO_SIGMA = 1.4826
# OpenCV 8 bit girdi ve katsayıları dört kat büyük Sobel çekirdeği kullanır.
OPENCV_THRESHOLD_SCALE = opencv_kenar.THRESHOLD_SCALE


@dataclass(frozen=True)
class EdgeResult:
    image: np.ndarray
    smoothed: np.ndarray
    magnitude: np.ndarray | None
    response: np.ndarray | None
    edges: np.ndarray
    local_noise: np.ndarray | None


def open_rgb(path):
    """Okuma yönünü düzelt ve saydam alanları beyaz zeminle birleştir."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            return Image.alpha_composite(background, rgba).convert("RGB")
        return image.convert("RGB")


def grayscale(image):
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def gray_image(values):
    return Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8))


def overlay_edges(image, edges):
    """İkili kenar haritasını renkli görüntünün üzerine bindir."""
    pixels = np.array(image.convert("RGB"))
    pixels[edges] = (64, 218, 246)
    return Image.fromarray(pixels)


def gradient(image, method):
    smooth_weights = {
        "Prewitt": PREWITT_SMOOTH,
        "Sobel": SOBEL_SMOOTH,
        "Canny": SOBEL_SMOOTH,
        LOCAL: SCHARR_SMOOTH,
    }[method]
    gx = ndi.correlate1d(image, DERIVATIVE, axis=1, mode="reflect")
    gy = ndi.correlate1d(image, DERIVATIVE, axis=0, mode="reflect")
    gx = ndi.correlate1d(gx, smooth_weights, axis=0, mode="reflect")
    gy = ndi.correlate1d(gy, smooth_weights, axis=1, mode="reflect")
    return gx, gy


def suppress_non_maxima(magnitude, gx, gy):
    """Gradyan boyunca iki komşuyu çift doğrusal enterpolasyonla örnekle."""
    active = magnitude > 0
    dx = np.divide(gx, magnitude, out=np.zeros_like(gx), where=active)
    dy = np.divide(gy, magnitude, out=np.zeros_like(gy), where=active)
    rows, columns = np.indices(magnitude.shape, dtype=np.float32)
    forward = ndi.map_coordinates(
        magnitude, (rows + dy, columns + dx), order=1, mode="nearest"
    )
    backward = ndi.map_coordinates(
        magnitude, (rows - dy, columns - dx), order=1, mode="nearest"
    )
    # Düz sırtlarda aynı gradyan doğrultusunda tek tarafı koru.
    keep = active & (magnitude >= forward) & (magnitude > backward)
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    return np.where(keep, magnitude, 0)


@lru_cache(maxsize=64)
def noise_scales(method, sigma):
    """Birim beyaz gürültüde Gauss artığının ve bir gradyan bileşeninin standart sapması.

    İkisi de doğrusal süzgeç olduğu için standart sapma, dürtü yanıtının
    katsayılarının kareleri toplamının köküdür.
    """
    radius = int(np.ceil(4 * sigma)) + 2
    impulse = np.zeros((2 * radius + 1,) * 2)
    impulse[radius, radius] = 1.0
    smoothed = ndi.gaussian_filter(impulse, sigma, mode="constant")
    gx, _ = gradient(smoothed, method)
    residual = float(np.sqrt(np.sum((impulse - smoothed) ** 2)))
    return residual, float(np.sqrt(np.sum(gx ** 2)))


def gradient_noise(values, smoothed, method, sigma):
    """Gradyan bileşenindeki gürültünün yerel standart sapmasını tahmin et.

    Gauss artığının 11 × 11 alandaki medyanı 1,4826 ile çarpılınca artığın
    standart sapması bulunur. Bu değer, süzgeçlerin gürültüyü ne kadar
    azalttığına göre gradyan ölçeğine çevrilir.
    """
    residual_scale, gradient_scale = noise_scales(method, float(sigma))
    if residual_scale == 0:
        return np.zeros_like(values)
    mad = ndi.median_filter(np.abs(values - smoothed), size=NOISE_WINDOW, mode="reflect")
    return (MAD_TO_SIGMA * gradient_scale / residual_scale) * mad


def local_high_threshold(high, local_noise, gain=LOCAL_NOISE_GAIN):
    return np.maximum(high, gain * local_noise)


def threshold_edges(response, method, low, high, local_noise=None, gain=LOCAL_NOISE_GAIN):
    if local_noise is not None:
        high = local_high_threshold(high, local_noise, gain)
        low = np.maximum(low, LOCAL_LOW_RATIO * gain * local_noise)
    strong = (response > 0) & (response >= high)
    if method not in THINNED_METHODS or not strong.any():
        return strong

    weak_or_strong = (response > 0) & (response >= low)
    return ndi.binary_propagation(
        strong, structure=np.ones((3, 3), dtype=bool), mask=weak_or_strong
    )


def opencv_canny(values, sigma, low, high):
    """Çıktı 1: saf OpenCV (cv2.GaussianBlur + cv2.Canny) ile 8 bit girdide kenar bul.

    Eşikler proje biriminde verilir ve OpenCV birimine 255 × 4 ile çevrilir.
    """
    image = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    blurred, edges = opencv_kenar.gauss_canny(
        image, sigma, low * OPENCV_THRESHOLD_SCALE, high * OPENCV_THRESHOLD_SCALE)
    return blurred.astype(np.float32) / 255, edges


def detect(image, method="Canny", sigma=1.2, low=0.05, high=0.13, *,
           local=None, gain=LOCAL_NOISE_GAIN):
    """[0, 1] aralığındaki 2B diziyi süz ve ikili kenar haritası döndür.

    local=None ise yerel eşik yalnızca Yerel Scharr'da kullanılır. Ablasyon için
    OpenCV dışındaki yöntemlerde de açılabilir. OpenCV yalnızca Gauss çıktısını
    ve kenar haritasını verir.
    """
    if method not in AVAILABLE_METHODS:
        raise ValueError(f"Yöntem şunlardan biri olmalı: {', '.join(AVAILABLE_METHODS)}.")
    if method == OPENCV_CANNY and local:
        raise ValueError("OpenCV Canny yalnızca sabit eşiklerle çalışır.")
    if not np.isfinite(sigma) or not 0 <= sigma <= 20:
        raise ValueError("Gauss sigma değeri 0 ile 20 arasında olmalı.")
    if not 0 <= low <= high <= 1:
        raise ValueError("Eşikler 0 ≤ alt ≤ üst ≤ 1 koşulunu sağlamalı.")
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Yerel eşik kazancı sıfırdan büyük olmalı.")
    local = method == LOCAL if local is None else local

    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) < 3:
        raise ValueError("Görüntü en az 3 × 3 piksel boyutunda olmalı.")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Görüntü değerleri sonlu ve 0 ile 1 arasında olmalı.")

    if method == OPENCV_CANNY:
        smoothed, edges = opencv_canny(values, sigma, low, high)
        return EdgeResult(values, smoothed, None, None, edges, None)

    smoothed = ndi.gaussian_filter(values, sigma, mode="reflect")

    gx, gy = gradient(smoothed, method)
    magnitude = np.hypot(gx, gy)
    response = (
        suppress_non_maxima(magnitude, gx, gy) if method in THINNED_METHODS else magnitude
    )
    local_noise = gradient_noise(values, smoothed, method, sigma) if local else None
    edges = threshold_edges(response, method, low, high, local_noise, gain)
    return EdgeResult(values, smoothed, magnitude, response, edges, local_noise)


def main():
    parser = argparse.ArgumentParser(
        description="Canny, OpenCV Canny, Sobel, Prewitt veya Yerel Scharr ile kenar algıla."
    )
    parser.add_argument("girdi", type=Path, help="Giriş görseli")
    parser.add_argument("cikti", type=Path, help="Çıktı dosyası, örneğin kenarlar.png")
    parser.add_argument("--yontem", choices=AVAILABLE_METHODS, default="Canny")
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--alt", type=float, default=0.05)
    parser.add_argument("--ust", type=float, default=0.13)
    parser.add_argument("--kazanc", type=float, default=LOCAL_NOISE_GAIN,
                        help="Yerel Scharr: üst eşik gradyan gürültüsünün kaç katı olsun")
    parser.add_argument("--bindir", action="store_true", help="Renkli kenar bindirmesi kaydet")
    args = parser.parse_args()

    if args.girdi.resolve() == args.cikti.resolve():
        parser.error("Çıktı için giriş görselinden farklı bir dosya seçin.")
    try:
        image = open_rgb(args.girdi)
        result = detect(grayscale(image), args.yontem, args.sigma, args.alt, args.ust,
                        gain=args.kazanc)
        output = overlay_edges(image, result.edges) if args.bindir else gray_image(result.edges)
        output.save(args.cikti)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        parser.exit(2, f"Hata: {exc}\n")

    print(f"{args.yontem} · {image.width} × {image.height} px · "
          f"{np.count_nonzero(result.edges):,} kenar pikseli · {args.cikti}")


if __name__ == "__main__":
    main()
