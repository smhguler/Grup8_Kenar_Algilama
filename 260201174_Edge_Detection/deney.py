"""Sentetik doğruluk maskeleri üret, yöntemleri ölç ve karşılaştırmaları kaydet."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi

from edge_detection import (
    DUAL_THRESHOLD_METHODS, LOCAL, LOCAL_NOISE_GAIN, METHODS, OPENCV_CANNY,
    OPENCV_THRESHOLD_SCALE, detect, gray_image, grayscale, open_rgb, overlay_edges,
    threshold_edges,
)

ROOT = Path(__file__).resolve().parent
PHOTO = ROOT / "assets" / "astronaut.png"
SIZE = (384, 288)
SIGMA = 1.2
RADIUS = 1.5
TUNING_SCENE = 0
TUNING_SEEDS = (601, 602, 603)
TUNING_NOISE = (0.0, 0.06, 0.12)
TEST_SCENES = (1, 2, 3)
TEST_SEEDS = (101, 102, 103, 104)
TEST_NOISE = (0.0, 0.04, 0.08, 0.12)
REGIONAL_NOISE = 0.12
THRESHOLDS = (0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20)
# Yerel eşik kazancı adayları: üst eşik gradyan gürültüsünün kaç katı olacak.
# 10 kat, projenin ilk sürümündeki 2,4·n ayarına yaklaşık karşılık gelir.
GAINS = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0)
LOW_RATIO = 0.4

# Ablasyon: Sobel gradyanlı Canny'ye yalnızca yerel eşik eklenir. Böylece
# Yerel Scharr'daki farkın çekirdekten mi eşikten mi geldiği ayrılır.
ABLATION = "Canny + yerel eşik"
VARIANTS = {method: (method, method == LOCAL) for method in METHODS}
VARIANTS[ABLATION] = ("Canny", True)
VARIANTS[OPENCV_CANNY] = (OPENCV_CANNY, False)

# (çizim türü, koordinatlar, gri seviye)
LAYOUTS = (
    (
        ("rectangle", (32, 35, 146, 116), 208),
        ("ellipse", (215, 39, 332, 136), 115),
        ("polygon", ((66, 237), (165, 144), (269, 248)), 171),
    ),
    (
        ("rectangle", (31, 36, 154, 112), 221),
        ("ellipse", (210, 28, 356, 142), 161),
        ("polygon", ((52, 236), (157, 138), (263, 239)), 116),
        ("rectangle", (305, 173, 342, 249), 190),
    ),
    (
        ("polygon", ((22, 83), (81, 34), (170, 53), (173, 126), (74, 152)), 192),
        ("ellipse", (258, 36, 346, 121), 102),
        ("rectangle", (30, 201, 179, 226), 151),
        ("polygon", ((215, 239), (249, 150), (295, 204), (333, 161), (357, 244)), 224),
    ),
    (
        ("ellipse", (37, 36, 143, 144), 127),
        ("polygon", ((185, 116), (273, 32), (346, 102), (277, 142)), 219),
        ("rectangle", (39, 168, 117, 254), 171),
        ("ellipse", (181, 173, 345, 249), 196),
    ),
)


def scene(index):
    """Bir görüntü ve her şeklin bir piksellik iç sınırını üret."""
    labels = Image.new("L", SIZE)
    draw = ImageDraw.Draw(labels)
    layout = LAYOUTS[index]
    for label, (shape, coordinates, _) in enumerate(layout, 1):
        getattr(draw, shape)(coordinates, fill=label)

    label_map = np.asarray(labels)
    width, height = SIZE
    left_to_right = np.linspace(0.12, 0.24, width, dtype=np.float32)
    values = np.broadcast_to(left_to_right, (height, width)).copy()
    truth = np.zeros((height, width), dtype=bool)
    for label, (_, _, intensity) in enumerate(layout, 1):
        mask = label_map == label
        values[mask] = intensity / 255.0
        truth |= mask & ~ndi.binary_erosion(mask)
    return values, truth


def noisy(image, noise_sigma, seed, regional=False):
    if noise_sigma == 0:
        return image
    random = np.random.default_rng(seed)
    noise = random.normal(0, noise_sigma, image.shape).astype(np.float32)
    if regional:
        midpoint = image.shape[1] // 2
        noise[:, :midpoint] *= 0.25
        noise[:, midpoint:] *= 1.5
    return np.clip(image + noise, 0, 1)


def cases(indices, noise_levels, seeds, regional=False):
    for index in indices:
        clean, truth = scene(index)
        for level in noise_levels:
            repeats = (0,) if level == 0 else seeds
            for seed in repeats:
                yield index, level, seed, noisy(clean, level, seed, regional), truth


def edge_metrics(edges, truth, distance_to_truth):
    predicted = int(edges.sum())
    if predicted == 0:
        return dict(kesinlik=0.0, duyarlilik=0.0, f1=0.0, kenar_orani=0.0)
    precision = float((distance_to_truth[edges] <= RADIUS).mean())
    distance_to_edges = ndi.distance_transform_edt(~edges)
    recall = float((distance_to_edges[truth] <= RADIUS).mean())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(kesinlik=precision, duyarlilik=recall, f1=f1,
                kenar_orani=predicted / edges.size)


def tuning_cases(regional=True):
    """Ayrılmış sahnede tekdüze ve bölgesel gürültülü kalibrasyon görüntüleri."""
    yield from cases((TUNING_SCENE,), TUNING_NOISE, TUNING_SEEDS)
    if regional:
        yield from cases((TUNING_SCENE,), (REGIONAL_NOISE,), TUNING_SEEDS, regional=True)


def calibrate(regional=True, names=(*METHODS, ABLATION)):
    """Yalnızca ayrılmış sahnede üst eşiği, yerel eşikli yöntemlerde kazancı da seç.

    regional=False ise kalibrasyon yalnızca tekdüze gürültüyü görür. Bu ek deney,
    testte karşılaşılan daha güçlü gürültüye hazırlıksız yakalanmayı ölçer.
    """
    scores = {}
    for _, _, _, image, truth in tuning_cases(regional):
        distance = ndi.distance_transform_edt(~truth)
        for name in names:
            method, local = VARIANTS[name]
            result = detect(image, method, SIGMA, local=local)
            for gain in GAINS if local else (None,):
                for high in THRESHOLDS:
                    mask = threshold_edges(result.response, method, high * LOW_RATIO, high,
                                           result.local_noise, gain or LOCAL_NOISE_GAIN)
                    scores.setdefault((name, gain, high), []).append(
                        edge_metrics(mask, truth, distance)["f1"])

    params, curves = {}, {}
    for name in names:
        local = VARIANTS[name][1]
        candidates = [key for key in scores if key[0] == name]
        _, gain, high = max(candidates, key=lambda key: mean(scores[key]))
        params[name] = dict(ust_esik=high, kazanc=gain,
                            kalibrasyon_f1=mean(scores[name, gain, high]))
        if high in (THRESHOLDS[0], THRESHOLDS[-1]) or gain in (GAINS[0], GAINS[-1]):
            print(f"Uyarı: {name} için seçilen değer (üst eşik {high}, kazanç {gain}) "
                  "aday aralığının ucunda.")
        if local:
            curves[name] = {str(g): max(mean(scores[name, g, h]) for h in THRESHOLDS)
                            for g in GAINS}
    return params, curves


def run(image, name, params):
    method, local = VARIANTS[name]
    high, gain = params[name]["ust_esik"], params[name]["kazanc"]
    return detect(image, method, SIGMA, LOW_RATIO * high, high, local=local,
                  gain=gain or LOCAL_NOISE_GAIN)


def evaluate(params, conditions=(("Tekdüze", TEST_NOISE), ("Bölgesel", (REGIONAL_NOISE,)))):
    rows = []
    for kind, levels in conditions:
        for index, level, seed, image, truth in cases(
            TEST_SCENES, levels, TEST_SEEDS, regional=(kind == "Bölgesel")
        ):
            distance = ndi.distance_transform_edt(~truth)
            for name in params:
                method, _ = VARIANTS[name]
                high, gain = params[name]["ust_esik"], params[name]["kazanc"]
                result = run(image, name, params)
                rows.append(dict(
                    sahne=index, gurultu_tipi=kind, gurultu_sigma=level, tohum=seed,
                    yontem=name, gauss_sigma=SIGMA, ust_esik=high,
                    alt_esik=high * LOW_RATIO if method in DUAL_THRESHOLD_METHODS else "",
                    kazanc=gain or "",
                    **edge_metrics(result.edges, truth, distance),
                ))
    return rows


def conditions_of(rows):
    return dict.fromkeys((r["gurultu_tipi"], r["gurultu_sigma"]) for r in rows)


def select(rows, kind, level, name):
    return [row for row in rows if row["gurultu_tipi"] == kind
            and row["gurultu_sigma"] == level and row["yontem"] == name]


def aggregate(rows):
    metrics = ("kesinlik", "duyarlilik", "f1", "kenar_orani")
    summary = []
    names = dict.fromkeys(row["yontem"] for row in rows)
    for kind, level in conditions_of(rows):
        for name in names:
            group = select(rows, kind, level, name)
            f1 = [row["f1"] for row in group]
            summary.append(dict(
                gurultu_tipi=kind, gurultu_sigma=level, yontem=name, n=len(group),
                **{metric: mean(row[metric] for row in group) for metric in metrics},
                f1_std=stdev(f1) if len(f1) > 1 else 0.0,
                sahne_f1={str(s): mean(r["f1"] for r in group if r["sahne"] == s)
                          for s in TEST_SCENES},
            ))
    return summary


def paired(rows, name, reference="Canny"):
    """Aynı sahne ve tohumda iki yöntemin F1 farkı."""
    comparisons = []
    for kind, level in conditions_of(rows):
        ours = {(r["sahne"], r["tohum"]): r["f1"] for r in select(rows, kind, level, name)}
        base = {(r["sahne"], r["tohum"]): r["f1"] for r in select(rows, kind, level, reference)}
        diffs = [ours[key] - base[key] for key in base]
        comparisons.append(dict(
            gurultu_tipi=kind, gurultu_sigma=level, yontem=name, referans=reference,
            n=len(diffs), ortalama_fark=mean(diffs),
            fark_std=stdev(diffs) if len(diffs) > 1 else 0.0,
            daha_iyi=sum(d > 1e-9 for d in diffs), daha_kotu=sum(d < -1e-9 for d in diffs),
        ))
    return comparisons


def font(size, bold=False):
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidate = win_fonts / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(candidate), size) if candidate.is_file() else (
        ImageFont.load_default(size=size)
    )


def comparison_figure(elements, output, columns=3):
    """Özgün görüntüler ve çıktılardan kayıpsız karşılaştırma paneli oluştur."""
    width, height = 420, 315
    margin, gap, cap = 20, 20, 48
    rows = (len(elements) + columns - 1) // columns
    sheet = Image.new("RGB", (2 * margin + columns * width + (columns - 1) * gap,
                              2 * margin + rows * (height + cap) + (rows - 1) * gap),
                      "#e9eff6")
    draw = ImageDraw.Draw(sheet)
    for index, (caption, image) in enumerate(elements):
        row, col = divmod(index, columns)
        x = margin + col * (width + gap)
        y = margin + row * (height + cap + gap)
        draw.rectangle((x, y, x + width - 1, y + height + cap), fill="#ffffff")
        panel = ImageOps.pad(image.convert("RGB"), (width, height),
                             Image.Resampling.LANCZOS, color="#111b29")
        sheet.paste(panel, (x, y))
        draw.text((x + 15, y + height + 9), caption, "#162b42", font=font(25, True))
    sheet.save(output)


def save_figures(output, params):
    clean, truth = scene(2)
    sample = noisy(clean, 0.08, 101)
    synthetic = [("Gürültülü girdi", gray_image(sample)),
                 ("Referans sınır", gray_image(truth))]
    image = open_rgb(PHOTO)
    original = grayscale(image)
    natural = [("Fotoğraf", image)]
    for method in METHODS:
        synthetic.append((method, gray_image(run(sample, method, params).edges)))
        natural.append((method, gray_image(run(original, method, params).edges)))

    local = run(original, LOCAL, params)
    natural.append(("Yerel Scharr bindirmesi", overlay_edges(image, local.edges)))
    comparison_figure(synthetic, output / "sentetik_karsilastirma.png")
    comparison_figure(natural, output / "fotograf_karsilastirma.png")
    regional = noisy(clean, REGIONAL_NOISE, 101, regional=True)
    regional_views = [("Bölgesel gürültü", gray_image(regional))]
    for method in ("Canny", LOCAL):
        regional_views.append((method, gray_image(run(regional, method, params).edges)))
    comparison_figure(regional_views, output / "bolgesel_karsilastirma.png")


def write_measurements(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare_canny(output, rows, params):
    """Aynı sahneler ve eşiklerle çalışan iki Canny uygulamasının sonuçlarını kaydet."""
    methods = ("Canny", OPENCV_CANNY)
    comparison = [row for row in rows if row["yontem"] in methods]
    write_measurements(output / "canny_karsilastirma.csv", comparison)

    # İki kenar haritası arasındaki farkın görünür olduğu bir test örneği.
    sample_scene, sample_seed, sample_sigma = 2, 103, 0.12
    clean, _ = scene(sample_scene)
    sample = noisy(clean, sample_sigma, sample_seed)
    views = [("Gürültülü girdi", gray_image(sample))]
    for method, label in zip(methods, ("Canny (proje)", OPENCV_CANNY)):
        views.append((label, gray_image(run(sample, method, params).edges)))
    comparison_figure(views, output / "canny_karsilastirma.png")

    # İki kenar haritası piksel düzeyinde ne kadar farklı?
    differing = opencv_edges = identical = 0
    for kind, levels in (("Tekdüze", TEST_NOISE), ("Bölgesel", (REGIONAL_NOISE,))):
        for _, _, _, image, _ in cases(TEST_SCENES, levels, TEST_SEEDS, kind == "Bölgesel"):
            ours, theirs = (run(image, method, params).edges for method in methods)
            count = int((ours != theirs).sum())
            differing += count
            identical += count == 0
            opencv_edges += int(theirs.sum())

    overall = {}
    for name in methods:
        group = [row for row in comparison if row["yontem"] == name]
        overall[name] = {metric: mean(row[metric] for row in group)
                         for metric in ("kesinlik", "duyarlilik", "f1")}
    difference = paired(comparison, OPENCV_CANNY)
    high = params["Canny"]["ust_esik"]
    low = high * LOW_RATIO
    return dict(
        opencv_surumu=cv2.__version__, test_ornek_sayisi=len(comparison) // len(methods),
        alt_esik=low, ust_esik=high,
        opencv_alt_esik=low * OPENCV_THRESHOLD_SCALE,
        opencv_ust_esik=high * OPENCV_THRESHOLD_SCALE,
        tum_goruntuler=overall, sonuclar=aggregate(comparison),
        farkli_kenar_pikseli=differing, opencv_kenar_pikseli=opencv_edges,
        birebir_ayni_goruntu=identical,
        eslestirilmis_karsilastirma=difference,
        gorsel_ornek=dict(sahne=sample_scene, tohum=sample_seed, gurultu_tipi="Tekdüze",
                        gurultu_sigma=sample_sigma),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cikti", type=Path, default=ROOT / "sonuclar")
    args = parser.parse_args()
    args.cikti.mkdir(parents=True, exist_ok=True)

    params, curves = calibrate()
    # Eşikler yalnızca proje Canny'sinin kalibrasyonundan gelir ve iki sürümde aynıdır.
    matched_params = {**params, OPENCV_CANNY: params["Canny"]}
    all_rows = evaluate(matched_params)
    rows = [row for row in all_rows if row["yontem"] != OPENCV_CANNY]
    opencv_comparison = compare_canny(args.cikti, all_rows, matched_params)
    summary = aggregate(rows)
    comparisons = paired(rows, LOCAL) + paired(rows, ABLATION)
    # Ek deney: eşikler bölgesel gürültüyü hiç görmeden seçilirse ne olur?
    uniform_params, _ = calibrate(regional=False, names=("Canny", LOCAL))
    uniform_summary = aggregate(evaluate(uniform_params, (("Bölgesel", (REGIONAL_NOISE,)),)))
    write_measurements(args.cikti / "olcumler.csv", rows)
    with (args.cikti / "ozet.json").open("w", encoding="utf-8") as stream:
        json.dump(dict(
            gauss_sigma=SIGMA, tolerans_px=RADIUS, dusuk_esik_orani=LOW_RATIO,
            ust_esikler={name: p["ust_esik"] for name, p in params.items()},
            yerel_kazanc=params[LOCAL]["kazanc"],
            parametreler=params,
            kalibrasyon_kazanc_egrisi=curves,
            test_ornek_sayisi=len(rows) // len(params),
            sonuclar=summary,
            eslestirilmis_karsilastirma=comparisons,
            opencv_karsilastirma=opencv_comparison,
            ek_deney_tekduze_kalibrasyon=dict(
                aciklama="Eşikler yalnızca tekdüze gürültüyle seçildi, bölgesel testte ölçüldü.",
                parametreler=uniform_params, sonuclar=uniform_summary,
            ),
        ), stream, ensure_ascii=False, indent=2)
    save_figures(args.cikti, params)

    print(f"{len(rows) // len(params)} test görüntüsü, {len(rows)} ölçüm")
    for name, p in params.items():
        gain = f", kazanç {p['kazanc']}" if p["kazanc"] else ""
        print(f"Kalibrasyon  {name:18} üst eşik {p['ust_esik']}{gain}  "
              f"(F1 {p['kalibrasyon_f1']:.4f})")
    if params[LOCAL]["kazanc"] != LOCAL_NOISE_GAIN:
        print(f"Not: edge_detection.LOCAL_NOISE_GAIN değerini {params[LOCAL]['kazanc']} yapın.")
    for group in summary:
        print(f"{group['gurultu_tipi']:8}  {group['gurultu_sigma']:.2f}  {group['yontem']:18}  "
              f"F1={group['f1']:.3f} ± {group['f1_std']:.3f}  n={group['n']}")
    for c in comparisons:
        print(f"{c['yontem']:18} − {c['referans']}  {c['gurultu_tipi']:8} {c['gurultu_sigma']:.2f}  "
              f"fark {c['ortalama_fark']:+.4f}  daha iyi {c['daha_iyi']}/{c['n']}, "
              f"daha kötü {c['daha_kotu']}/{c['n']}")
    print("Ek deney, yalnızca tekdüze gürültüyle kalibrasyon:")
    for group in uniform_summary:
        p = uniform_params[group["yontem"]]
        print(f"  {group['yontem']:12} üst eşik {p['ust_esik']}  kazanç {p['kazanc'] or '-'}  "
              f"bölgesel F1={group['f1']:.3f} ± {group['f1_std']:.3f}")
    print(f"OpenCV {opencv_comparison['opencv_surumu']} ile Canny karşılaştırması "
          f"({opencv_comparison['test_ornek_sayisi']} görüntü, eşlenmiş eşikler):")
    for name, metrics in opencv_comparison["tum_goruntuler"].items():
        print(f"  {name:12} kesinlik={metrics['kesinlik']:.3f}  "
              f"duyarlılık={metrics['duyarlilik']:.3f}  F1={metrics['f1']:.3f}")
    print(f"Çıktılar: {args.cikti}")


if __name__ == "__main__":
    main()
