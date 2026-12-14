"""ozet.json'dan rapor.html üret. PDF için: rapor_pdf.cmd"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "260201174_Edge_Detection"
SUMMARY = json.loads((PROJECT / "sonuclar" / "ozet.json").read_text(encoding="utf-8"))
LOCAL, ABLATION = "Yerel Scharr", "Canny + yerel eşik"
METHODS = ("Sobel", "Prewitt", "Canny", LOCAL, ABLATION)


def tr(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def row_of(results, kind, level, method):
    return next(r for r in results if r["gurultu_tipi"] == kind
                and abs(r["gurultu_sigma"] - level) < 1e-9 and r["yontem"] == method)


def condition_label(kind, level):
    return "0,03 / 0,18 (bölgesel)" if kind == "Bölgesel" else tr(level, 2)


def f1_table():
    conditions = dict.fromkeys((r["gurultu_tipi"], r["gurultu_sigma"]) for r in SUMMARY["sonuclar"])
    head = "".join(f"<th>{m}</th>" for m in METHODS)
    body = []
    for kind, level in conditions:
        rows = [row_of(SUMMARY["sonuclar"], kind, level, m) for m in METHODS]
        best = max(r["f1"] for r in rows)
        cells = "".join(
            f'<td class="{"best" if r["f1"] > best - 5e-4 else ""}">{tr(r["f1"])}'
            f'<span class="sd"> ± {tr(r["f1_std"])}</span></td>' for r in rows)
        css = ' class="hl"' if kind == "Bölgesel" else ""
        body.append(f"<tr{css}><td>{condition_label(kind, level)}</td>"
                    f"<td class=n>{rows[0]['n']}</td>{cells}</tr>")
    return (f'<table class="data"><thead><tr><th>Gürültü σ</th><th class=n>n</th>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table>')


def regional_table():
    main = {m: row_of(SUMMARY["sonuclar"], "Bölgesel", 0.12, m) for m in ("Canny", LOCAL)}
    extra = SUMMARY["ek_deney_tekduze_kalibrasyon"]
    extra_rows = {r["yontem"]: r for r in extra["sonuclar"]}
    params, extra_params = SUMMARY["parametreler"], extra["parametreler"]

    def setting(p):
        return f'H = {tr(p["ust_esik"], 2)}' + (f', c = {tr(p["kazanc"], 1)}' if p["kazanc"] else "")

    lines = []
    for title, rows, prm in (
        ("Ana deney: kalibrasyonda bölgesel gürültü de var", main, params),
        ("Ek deney: kalibrasyon yalnızca tekdüze gürültü", extra_rows, extra_params),
    ):
        lines.append(f'<tr class="group"><td colspan=5>{title}</td></tr>')
        for m in ("Canny", LOCAL):
            r = rows[m]
            lines.append(f"<tr><td>{m}</td><td>{setting(prm[m])}</td><td>{tr(r['kesinlik'])}</td>"
                         f"<td>{tr(r['duyarlilik'])}</td><td>{tr(r['f1'])}"
                         f"<span class=sd> ± {tr(r['f1_std'])}</span></td></tr>")
    return ('<table class="data"><thead><tr><th>Yöntem</th><th>Seçilen ayar</th>'
            '<th>Kesinlik</th><th>Duyarlılık</th><th>F1</th></tr></thead>'
            f'<tbody>{"".join(lines)}</tbody></table>')


def gain_table():
    curve = SUMMARY["kalibrasyon_kazanc_egrisi"][LOCAL]
    chosen = SUMMARY["yerel_kazanc"]
    head = "".join(f'<th class="{"best" if float(g) == chosen else ""}">{tr(float(g), 1)}</th>'
                   for g in curve)
    cells = "".join(f'<td class="{"best" if float(g) == chosen else ""}">{tr(v)}</td>'
                    for g, v in curve.items())
    return (f'<table class="data compact"><thead><tr><th>c</th>{head}</tr></thead>'
            f'<tbody><tr><td>F1</td>{cells}</tr></tbody></table>')


def paired_sentence(level, kind="Tekdüze"):
    c = next(x for x in SUMMARY["eslestirilmis_karsilastirma"] if x["yontem"] == LOCAL
             and x["gurultu_tipi"] == kind and abs(x["gurultu_sigma"] - level) < 1e-9)
    sign = "+" if c["ortalama_fark"] >= 0 else "−"
    return (f"ortalama fark {sign}{tr(abs(c['ortalama_fark']))}, daha iyi {c['daha_iyi']}/{c['n']}, "
            f"daha kötü {c['daha_kotu']}/{c['n']}")


def opencv_table(comparison):
    results = comparison["sonuclar"]
    methods = ("Canny", "OpenCV Canny")
    conditions = dict.fromkeys((r["gurultu_tipi"], r["gurultu_sigma"]) for r in results)

    def cells(rows):
        return "".join(f"<td>{tr(row[metric])}</td>"
                       for row in rows for metric in ("kesinlik", "duyarlilik", "f1"))

    lines = []
    for kind, level in conditions:
        rows = [row_of(results, kind, level, method) for method in methods]
        lines.append(f"<tr><td>{condition_label(kind, level)}</td><td>{rows[0]['n']}</td>"
                     f"{cells(rows)}</tr>")
    overall = comparison["tum_goruntuler"]
    lines.append(f'<tr class="hl"><td>Tüm görüntüler</td><td>{comparison["test_ornek_sayisi"]}</td>'
                 f"{cells([overall[method] for method in methods])}</tr>")
    labels = "<th>Kesinlik</th><th>Duyarlılık</th><th>F1</th>" * 2
    return ('<table class="data compact"><thead><tr><th rowspan="2">Gürültü σ</th>'
            '<th rowspan="2">n</th><th class="method" colspan="3">Canny (proje)</th>'
            '<th class="method" colspan="3">OpenCV Canny</th></tr>'
            f'<tr>{labels}</tr></thead><tbody>{"".join(lines)}</tbody></table>')


def opencv_appendix(comparison):
    sample = comparison["gorsel_ornek"]
    with (PROJECT / "sonuclar" / "canny_karsilastirma.csv").open(encoding="utf-8-sig") as rows:
        sample_f1 = {row["yontem"]: tr(float(row["f1"])) for row in csv.DictReader(rows)
                     if int(row["sahne"]) == sample["sahne"] and int(row["tohum"]) == sample["tohum"]
                     and row["gurultu_tipi"] == sample["gurultu_tipi"]
                     and float(row["gurultu_sigma"]) == sample["gurultu_sigma"]}
    overall = comparison["tum_goruntuler"]
    regional = [row_of(comparison["sonuclar"], "Bölgesel", 0.12, name)["f1"] for name in overall]
    difference = overall["OpenCV Canny"]["f1"] - overall["Canny"]["f1"]
    return f'''<section class="appendix" id="opencv">
<h2>Ek A. OpenCV Canny karşılaştırması</h2>
<p>Proje Canny’si ve OpenCV Canny aynı {comparison['test_ornek_sayisi']} test görüntüsünde ölçüldü.
İki yöntemde de aynı referans sınır ve {tr(SUMMARY['tolerans_px'], 1)} piksel eşleşme toleransı kullanıldı.
Tablodaki değerler görüntü başına hesaplanan ölçümlerin ortalamasıdır.</p>
<p>İki uygulama ortak Gauss çıktısından (σ = {tr(SUMMARY['gauss_sigma'], 1)} piksel) başlar. Proje Canny’si
Sobel gradyanı, çift doğrusal enterpolasyonla inceltme ve histerezis adımlarını ayrı uygular. OpenCV
{comparison['opencv_surumu']} için Gauss çıktısı 8 bite dönüştürülür ve <code>cv2.Canny</code>, 3 × 3 Sobel
ve L2 gradyanla çalıştırılır [6]. Proje Canny’sinin alt ve üst eşikleri {tr(comparison['alt_esik'])} ve
{tr(comparison['ust_esik'])} değerindedir. 8 bit yoğunluk aralığı ve Sobel ölçeği için bu eşikler 255 × 4
ile çarpıldığında OpenCV eşikleri {tr(comparison['opencv_alt_esik'], 2)} ve
{tr(comparison['opencv_ust_esik'], 2)} olur.</p>
<p class="caption">Tablo A1. Gürültü koşuluna göre kesinlik, duyarlılık ve F1.</p>
{opencv_table(comparison)}
<figure>
  <img src="../260201174_Edge_Detection/sonuclar/canny_karsilastirma.png" alt="Gürültülü girdi ve iki Canny kenar haritası">
  <figcaption>Şekil A1. Sahne {sample['sahne']}, tohum {sample['tohum']}, tekdüze σ = {tr(sample['gurultu_sigma'], 2)}.
  Farkı göstermek için seçilen bu örnekte F1, proje Canny’sinde {sample_f1['Canny']}, OpenCV’de
  {sample_f1['OpenCV Canny']}.</figcaption>
</figure>
<p>Genel ortalamada OpenCV ile proje Canny’sinin F1 farkı {tr(difference, 4)}. Bölgesel gürültüde
proje Canny’si {tr(regional[0])} ve OpenCV {tr(regional[1])} F1 verdi. 8 bit dönüşüm ve farklı inceltme
kuralları piksel farklarına katkıda bulunabilir. Ölçümler üç sentetik sahne ve ortak eşik çifti için geçerlidir.</p>
<p class="caption">[6] OpenCV, <a href="https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html">Canny Edge Detection</a>.</p>
</section>'''


TEMPLATE = (HERE / "rapor_sablon.html").read_text(encoding="utf-8")
comparison = SUMMARY.get("opencv_karsilastirma")
appendix_link = '<p><a href="#opencv">OpenCV Canny karşılaştırması Ek A’da yer alır.</a></p>' if comparison else ""
html = (TEMPLATE
        .replace("{{F1_TABLOSU}}", f1_table())
        .replace("{{BOLGESEL_TABLOSU}}", regional_table())
        .replace("{{KAZANC_TABLOSU}}", gain_table())
        .replace("{{ESLESME_008}}", paired_sentence(0.08))
        .replace("{{ESLESME_012}}", paired_sentence(0.12))
        .replace("{{ESLESME_BOLGESEL}}", paired_sentence(0.12, "Bölgesel"))
        .replace("{{OPENCV_EK_BAGLANTISI}}", appendix_link)
        .replace("{{OPENCV_EK}}", opencv_appendix(comparison) if comparison else ""))
(HERE / "rapor.html").write_text(html, encoding="utf-8")
print("rapor.html yazıldı")
