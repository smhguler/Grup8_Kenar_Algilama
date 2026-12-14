"""Çıktı 2 kıyaslaması: kendi Canny'miz ile OpenCV'yi aynı girdilerde karşılaştır.

Çıktılar: sonuclar/opencv_kiyas.csv, opencv_kiyas.json, opencv_kiyas.png
"""

import csv
import json
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import kendi_canny
import opencv_kenar
from deney import (LOW_RATIO, PHOTO, REGIONAL_NOISE, ROOT, SIGMA, TEST_NOISE, TEST_SCENES,
                   TEST_SEEDS, cases, comparison_figure, edge_metrics)

OUTPUT = ROOT / "sonuclar"


def timed(function, *args, repeat=3):
    best, result = float("inf"), None
    for _ in range(repeat):
        start = perf_counter()
        result = function(*args)
        best = min(best, perf_counter() - start)
    return result, 1000 * best


def high_threshold():
    summary = json.loads((OUTPUT / "ozet.json").read_text(encoding="utf-8"))
    return float(summary["ust_esikler"]["Canny"])


def main():
    high = high_threshold() * opencv_kenar.THRESHOLD_SCALE
    low = LOW_RATIO * high
    rows = []
    images = [(kind, *case) for kind, levels, regional in (
        ("Tekdüze", TEST_NOISE, False), ("Bölgesel", (REGIONAL_NOISE,), True))
        for case in cases(TEST_SCENES, levels, TEST_SEEDS, regional)]
    for kind, scene, level, seed, image, truth in images:
        image8 = np.rint(image * 255).astype(np.uint8)
        (cv_blur, cv_edges), cv_ms = timed(opencv_kenar.gauss_canny, image8, SIGMA, low, high)
        (own_blur, own_edges), own_ms = timed(kendi_canny.gauss_canny, image8, SIGMA, low, high)
        distance = ndi.distance_transform_edt(~truth)
        cv_f1 = edge_metrics(cv_edges, truth, distance)["f1"]
        own_f1 = edge_metrics(own_edges, truth, distance)["f1"]
        rows.append(dict(
            gurultu_tipi=kind, gurultu_sigma=level, sahne=scene, tohum=seed,
            gauss_farkli_piksel=int((cv_blur != own_blur).sum()),
            kenar_farkli_piksel=int((cv_edges != own_edges).sum()),
            opencv_kenar_piksel=int(cv_edges.sum()), kendi_kenar_piksel=int(own_edges.sum()),
            opencv_f1=cv_f1, kendi_f1=own_f1, opencv_ms=cv_ms, kendi_ms=own_ms,
        ))

    # Fotoğrafta farklı σ ve eşiklerle de dene.
    photo = opencv_kenar.read_gray(PHOTO)
    grid = []
    for sigma in (0.8, 1.2, 2.0, 3.0):
        for scale in (0.10, 0.18, 0.30):
            hi = scale * opencv_kenar.THRESHOLD_SCALE
            _, cv_edges = opencv_kenar.gauss_canny(photo, sigma, LOW_RATIO * hi, hi)
            _, own_edges = kendi_canny.gauss_canny(photo, sigma, LOW_RATIO * hi, hi)
            grid.append(dict(sigma=sigma, ust_esik=hi, opencv_kenar_piksel=int(cv_edges.sum()),
                             kenar_farkli_piksel=int((cv_edges != own_edges).sum())))

    (cv_blur, cv_edges), cv_ms = timed(opencv_kenar.gauss_canny, photo, SIGMA, low, high)
    (_, own_edges), own_ms = timed(kendi_canny.gauss_canny, photo, SIGMA, low, high)
    difference = cv_edges != own_edges
    diff_view = np.zeros((*photo.shape, 3), np.uint8)
    diff_view[cv_edges & ~difference] = (90, 90, 90)
    diff_view[difference] = (255, 60, 60)
    comparison_figure([
        ("Fotoğraf (gri)", Image.fromarray(photo)),
        ("OpenCV Canny", Image.fromarray(cv_edges.astype(np.uint8) * 255)),
        ("Kendi Canny", Image.fromarray(own_edges.astype(np.uint8) * 255)),
        (f"Fark: {int(difference.sum())} piksel", Image.fromarray(diff_view)),
    ], OUTPUT / "opencv_kiyas.png", columns=4)

    with (OUTPUT / "opencv_kiyas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        opencv_surumu=cv2.__version__, gauss_sigma=SIGMA,
        opencv_alt_esik=low, opencv_ust_esik=high,
        test_goruntu_sayisi=len(rows),
        birebir_ayni_goruntu=sum(r["kenar_farkli_piksel"] == 0 for r in rows),
        toplam_farkli_kenar_pikseli=sum(r["kenar_farkli_piksel"] for r in rows),
        toplam_farkli_gauss_pikseli=sum(r["gauss_farkli_piksel"] for r in rows),
        toplam_opencv_kenar_pikseli=sum(r["opencv_kenar_piksel"] for r in rows),
        opencv_f1=mean(r["opencv_f1"] for r in rows), kendi_f1=mean(r["kendi_f1"] for r in rows),
        opencv_ms=mean(r["opencv_ms"] for r in rows), kendi_ms=mean(r["kendi_ms"] for r in rows),
        fotograf=dict(opencv_kenar_piksel=int(cv_edges.sum()),
                      kenar_farkli_piksel=int(difference.sum()),
                      opencv_ms=cv_ms, kendi_ms=own_ms, sigma_esik_izgarasi=grid),
    )
    (OUTPUT / "opencv_kiyas.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OpenCV {cv2.__version__}, eşikler {low:.2f} / {high:.2f}, σ = {SIGMA}")
    print(f"{len(rows)} test görüntüsü: birebir aynı {summary['birebir_ayni_goruntu']}/{len(rows)}, "
          f"farklı kenar pikseli {summary['toplam_farkli_kenar_pikseli']} / "
          f"{summary['toplam_opencv_kenar_pikseli']}")
    print(f"F1: OpenCV {summary['opencv_f1']:.4f}, kendi {summary['kendi_f1']:.4f}")
    print(f"Süre: OpenCV {summary['opencv_ms']:.2f} ms, kendi {summary['kendi_ms']:.1f} ms")
    print(f"Fotoğraf: {int(difference.sum())} farklı piksel; σ/eşik ızgarasında toplam "
          f"{sum(g['kenar_farkli_piksel'] for g in grid)} farklı piksel ({len(grid)} ayar)")


if __name__ == "__main__":
    main()
