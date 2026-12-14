"""Çıktı 2: OpenCV'nin Canny yöntemi, yalnızca NumPy ile.

cv2.GaussianBlur + cv2.Canny(L2gradient=True) ile aynı adımları izler:
1. 8 bit sabit noktalı Gauss (OpenCV çekirdeği, kenarda yansıtma 101)
2. 3 × 3 tam sayı Sobel (kenarda tekrar)
3. Gradyan yönünü 4 yöne yuvarlayan inceltme (OpenCV'nin eşitlik kuralları)
4. 8 komşulu histerezis
Eşikler OpenCV ile aynı birimdedir (8 bit görüntü, ölçeksiz Sobel).
"""

import numpy as np

# tan(22,5°) · 2^15, OpenCV'deki tam sayı sabiti.
TG22 = int(0.4142135623730950488016887242097 * (1 << 15) + 0.5)


def gauss_kernel(sigma):
    """OpenCV'nin 8 bit Gauss çekirdeği: katsayılar 1/256 biriminde, toplamı 256."""
    size = int(np.rint(sigma * 6 + 1)) | 1
    x = np.arange(1 - size, size, 2, dtype=np.float64)  # merkezden uzaklığın 2 katı
    values = np.exp(x * x * (-0.125 / (sigma * sigma)))
    weights = values / (2 * values[: size // 2].sum() + 1.0)
    kernel = np.zeros(size, np.int64)
    error, total = 0.0, 0
    for i in range(size // 2):  # yuvarlama hatası bir sonraki katsayıya aktarılır
        adjusted = weights[i] * 256 + error
        kernel[i] = kernel[size - 1 - i] = int(np.rint(adjusted))
        error = adjusted - kernel[i]
        total += kernel[i]
    kernel[size // 2] = 256 - 2 * total
    return kernel


def gaussian_blur(image, sigma):
    """8 bit görüntüyü ayrılabilir tam sayı çekirdekle yumuşat."""
    if sigma <= 0:
        return image.copy()
    kernel = gauss_kernel(sigma)
    radius = len(kernel) // 2
    values = image.astype(np.int64)
    height, width = values.shape
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="reflect")
    rows = sum(k * padded[:, i:i + width] for i, k in enumerate(kernel))
    padded = np.pad(rows, ((radius, radius), (0, 0)), mode="reflect")
    total = sum(k * padded[i:i + height, :] for i, k in enumerate(kernel))
    return np.clip((total + (1 << 15)) >> 16, 0, 255).astype(np.uint8)


def sobel(image):
    """3 × 3 Sobel; kenar pikselleri tekrarlanır."""
    p = np.pad(image.astype(np.int64), 1, mode="edge")
    dx = (p[:-2, 2:] - p[:-2, :-2]) + 2 * (p[1:-1, 2:] - p[1:-1, :-2]) + (p[2:, 2:] - p[2:, :-2])
    dy = (p[2:, :-2] - p[:-2, :-2]) + 2 * (p[2:, 1:-1] - p[:-2, 1:-1]) + (p[2:, 2:] - p[:-2, 2:])
    return dx, dy


def non_maximum_suppression(dx, dy, magnitude):
    """Gradyan yönündeki iki komşudan büyük olan pikselleri işaretle."""
    m = np.pad(magnitude, 1)  # görüntü dışı 0
    left, right, up, down = m[1:-1, :-2], m[1:-1, 2:], m[:-2, 1:-1], m[2:, 1:-1]
    up_left, up_right = m[:-2, :-2], m[:-2, 2:]
    down_left, down_right = m[2:, :-2], m[2:, 2:]
    center = magnitude
    ax, ay = np.abs(dx), np.abs(dy) << 15
    tg22x = ax * TG22
    horizontal = ay < tg22x
    vertical = ~horizontal & (ay > tg22x + (ax << 16))
    opposite_signs = (dx < 0) != (dy < 0)
    diagonal = np.where(opposite_signs,
                        (center > up_right) & (center > down_left),
                        (center > up_left) & (center > down_right))
    return np.where(horizontal, (center > left) & (center >= right),
                    np.where(vertical, (center > up) & (center >= down), diagonal))


def hysteresis(candidates, strong):
    """Güçlü piksellerden başlayıp 8 komşulukla bağlı adayları ekle."""
    height, width = candidates.shape
    allowed = np.zeros((height + 2, width + 2), bool)
    allowed[1:-1, 1:-1] = candidates
    edges = np.zeros_like(allowed)
    stack = [(y + 1, x + 1) for y, x in zip(*np.nonzero(strong))]
    for y, x in stack:
        edges[y, x] = True
    while stack:
        y, x = stack.pop()
        for ny in (y - 1, y, y + 1):
            for nx in (x - 1, x, x + 1):
                if allowed[ny, nx] and not edges[ny, nx]:
                    edges[ny, nx] = True
                    stack.append((ny, nx))
    return edges[1:-1, 1:-1]


def canny(image, low, high):
    """cv2.Canny(image, low, high, apertureSize=3, L2gradient=True) karşılığı."""
    low, high = min(low, high), max(low, high)
    dx, dy = sobel(image)
    magnitude = dx * dx + dy * dy  # L2, OpenCV gibi kare olarak karşılaştırılır
    low2 = int(np.floor(min(low, 32767.0) ** 2)) if low > 0 else int(np.floor(low))
    high2 = int(np.floor(min(high, 32767.0) ** 2)) if high > 0 else int(np.floor(high))
    candidates = non_maximum_suppression(dx, dy, magnitude) & (magnitude > low2)
    return hysteresis(candidates, candidates & (magnitude > high2))


def gauss_canny(image, sigma, low, high):
    """Gauss + Canny. image: 2B uint8. (yumuşatılmış, kenar) döndürür."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Girdi 2B uint8 gri görüntü olmalı.")
    blurred = gaussian_blur(image, sigma)
    return blurred, canny(blurred, low, high)
