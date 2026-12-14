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


def thousands(value):
    return f"{value:,}".replace(",", ".")


def kiyas_rows():
    with (PROJECT / "sonuclar" / "opencv_kiyas.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def opencv_table(rows):
    conditions = dict.fromkeys((r["gurultu_tipi"], float(r["gurultu_sigma"])) for r in rows)
    lines = []
    for kind, level in conditions:
        group = [r for r in rows if r["gurultu_tipi"] == kind and float(r["gurultu_sigma"]) == level]
        lines.append(_opencv_line(condition_label(kind, level), group))
    lines.append(_opencv_line("Tüm görüntüler", rows, css=' class="hl"'))
    return ('<table class="data"><thead><tr><th>Gürültü σ</th><th>n</th><th>Farklı kenar pikseli</th>'
            '<th>Birebir aynı</th><th>F1 OpenCV</th><th>F1 kendi</th><th>Süre OpenCV</th>'
            f'<th>Süre kendi</th></tr></thead><tbody>{"".join(lines)}</tbody></table>')


def _opencv_line(label, group, css=""):
    def avg(key):
        return sum(float(r[key]) for r in group) / len(group)
    differing = sum(int(r["kenar_farkli_piksel"]) for r in group)
    total = sum(int(r["opencv_kenar_piksel"]) for r in group)
    same = sum(int(r["kenar_farkli_piksel"]) == 0 for r in group)
    return (f"<tr{css}><td>{label}</td><td>{len(group)}</td><td>{differing} / {thousands(total)}"
            f"</td><td>{same}/{len(group)}</td><td>{tr(avg('opencv_f1'))}</td><td>{tr(avg('kendi_f1'))}</td>"
            f"<td>{tr(avg('opencv_ms'), 2)} ms</td><td>{tr(avg('kendi_ms'), 1)} ms</td></tr>")


def opencv_section():
    k = json.loads((PROJECT / "sonuclar" / "opencv_kiyas.json").read_text(encoding="utf-8"))
    old = SUMMARY["opencv_karsilastirma"]
    photo = k["fotograf"]
    grid = photo["sigma_esik_izgarasi"]
    sigmas = ", ".join(tr(s, 1) for s in dict.fromkeys(g["sigma"] for g in grid))
    old_share = 100 * old["farkli_kenar_pikseli"] / old["opencv_kenar_pikseli"]
    speed = k["kendi_ms"] / k["opencv_ms"]
    same = old["birebir_ayni_goruntu"]
    same_text = (f"{old['test_ornek_sayisi']} görüntünün hiçbirinde haritalar aynı değildi" if same == 0
                 else f"yalnızca {same}/{old['test_ornek_sayisi']} görüntüde haritalar aynıydı")
    return f"""
<h2>2. OpenCV ile Canny ve kendi uygulamamız</h2>
<h3>2.1 Çıktı 1: OpenCV uygulaması</h3>
<p><code>opencv_kenar.py</code> görüntüyü <code>cv2.imdecode</code> ile gri okuyor, <code>cv2.GaussianBlur</code> ile σ = {tr(k['gauss_sigma'], 1)} piksel yumuşatıyor ve <code>cv2.Canny</code>’yi 3 × 3 Sobel ve L2 gradyanla (<code>L2gradient=True</code>) çalıştırıyor [6]. Eşikler {tr(k['opencv_alt_esik'], 2)} ve {tr(k['opencv_ust_esik'], 2)}. Bunlar projedeki 0,072 ve 0,18 eşiklerinin 8 bit yoğunluk aralığı ve ölçeksiz Sobel için 255 × 4 = 1020 ile çarpılmış hâli. Ölçümler OpenCV {k['opencv_surumu']} ile alındı. Aynı kıyaslamayı OpenCV 4.10 ve 4.14 ile de çalıştırdık, sonuç değişmedi.</p>

<h3>2.2 Çıktı 2: OpenCV’nin yöntemini kendimiz yazdık</h3>
<p><code>kendi_canny.py</code> aynı işi yalnızca NumPy ile yapıyor. Amacımız OpenCV’ye benzeyen bir Canny değil, OpenCV’nin kullandığı yöntemin kendisiydi. Bu yüzden OpenCV’nin kaynak kodundaki ayrıntıları da izledik [6]:</p>
<ol>
  <li><b>Gauss.</b> Çekirdek boyu OpenCV’nin 8 bit kuralıyla 6σ + 1’e yuvarlanıp tek sayı yapılıyor (σ = 1,2’de 9). Katsayılar 1/256 biriminde tam sayıya yuvarlanıyor, yuvarlama hatası bir sonraki katsayıya aktarılıyor. σ = 1,2’de çekirdek [0, 4, 21, 60, 86, 60, 21, 4, 0] / 256. Satır ve sütun geçişleri tam sayıyla yapılıyor, sonuç (toplam + 2¹⁵) / 2¹⁶ olarak yuvarlanıyor. Kenarda yansıtma 101 kullanılıyor.</li>
  <li><b>Sobel.</b> 3 × 3 tam sayı çekirdekleri, kenar pikselleri tekrarlanarak. Büyüklük dx² + dy² olarak tutuluyor, eşiklerin karesiyle karşılaştırılıyor.</li>
  <li><b>İnceltme.</b> Gradyan yönü 4 yöne yuvarlanıyor. tan 22,5° tam sayı sabitiyle (13573 / 2¹⁵) karşılaştırılıyor. Yatay ve dikey yönde piksel bir komşudan büyük, diğerinden büyük ya da eşit olmalı. Çapraz yönde iki komşudan da büyük olmalı. Bu eşitlik kuralları OpenCV ile aynı.</li>
  <li><b>Histerezis.</b> Alt eşiği aşan yerel en büyükler aday, üst eşiği aşanlar kesin kenar. Kesin kenarlardan başlayıp 8 komşulukla bağlı adaylar bir yığınla ekleniyor.</li>
</ol>

<h3>2.3 Kıyaslama</h3>
<p><code>opencv_kiyasla.py</code> iki uygulamayı aynı 8 bit girdide, aynı σ ve aynı eşiklerle çalıştırıyor. Test görüntüleri Bölüm 4’teki {k['test_goruntu_sayisi']} sentetik görüntü. Süre, üç denemenin en kısası.</p>
<div class="keep">
<p class="caption">Tablo 1. Kendi Canny’miz ile OpenCV. Farklı kenar pikseli: iki haritada değeri farklı olan piksel sayısı / OpenCV’nin kenar pikseli sayısı.</p>
{opencv_table(kiyas_rows())}
</div>
<p>{k['test_goruntu_sayisi']} görüntünün {k['birebir_ayni_goruntu']}’inde iki kenar haritası piksel piksel aynı. Gauss çıktıları da aynı ({k['toplam_farkli_gauss_pikseli']} farklı piksel). Fotoğrafta σ = {sigmas} ve üç farklı eşik çiftiyle {len(grid)} ayar denedik. Hepsinde fark {sum(g['kenar_farkli_piksel'] for g in grid)} piksel. OpenCV, C++ ve vektör komutlarıyla çalıştığı için yaklaşık {speed:.0f} kat daha hızlı.</p>
<figure>
  <img src="../260201174_Edge_Detection/sonuclar/opencv_kiyas.png" alt="Fotoğrafta OpenCV ve kendi Canny çıktısı">
  <figcaption>Şekil 1. Eileen Collins fotoğrafı, σ = {tr(k['gauss_sigma'], 1)}. OpenCV ve kendi Canny’miz {thousands(photo['opencv_kenar_piksel'])} kenar pikseli buldu. Fark haritasında kırmızı piksel yok.</figcaption>
</figure>

<h3>2.4 Neden birebir aynı olmalı?</h3>
<p>İlk denememizde Canny’yi kendi bildiğimiz gibi yazmıştık: scipy Gauss süzgeci ve gradyan yönünde çift doğrusal enterpolasyonla inceltme. Bu çeşit F1’de OpenCV’ye çok yakındı ({tr(old['tum_goruntuler']['Canny']['f1'])} ve {tr(old['tum_goruntuler']['OpenCV Canny']['f1'])}). Ama kenar haritalarını piksel piksel karşılaştırınca fark, OpenCV’nin kenar piksel sayısının %{tr(old_share, 1)} kadarıydı ve {same_text}. Yani yalnızca F1’e bakmak uygulama farklarını gizliyor. Bölüm 3–7’deki yerel eşik çalışması bu ilk Canny çeşidini kullanıyor.</p>
"""


def opencv_conclusion():
    k = json.loads((PROJECT / "sonuclar" / "opencv_kiyas.json").read_text(encoding="utf-8"))
    return (f"OpenCV’nin Canny yöntemini kendimiz yazdık. Kendi uygulamamız {k['test_goruntu_sayisi']} test "
            f"görüntüsünün {k['birebir_ayni_goruntu']}’inde ve fotoğrafta denenen her ayarda OpenCV ile piksel "
            f"piksel aynı kenar haritasını verdi. OpenCV ise yaklaşık {k['kendi_ms'] / k['opencv_ms']:.0f} kat daha hızlı.")


TEMPLATE = (HERE / "rapor_sablon.html").read_text(encoding="utf-8")
html = (TEMPLATE
        .replace("{{F1_TABLOSU}}", f1_table())
        .replace("{{BOLGESEL_TABLOSU}}", regional_table())
        .replace("{{KAZANC_TABLOSU}}", gain_table())
        .replace("{{ESLESME_008}}", paired_sentence(0.08))
        .replace("{{ESLESME_012}}", paired_sentence(0.12))
        .replace("{{ESLESME_BOLGESEL}}", paired_sentence(0.12, "Bölgesel"))
        .replace("{{OPENCV_BOLUMU}}", opencv_section())
        .replace("{{OPENCV_SONUC}}", opencv_conclusion()))
(HERE / "rapor.html").write_text(html, encoding="utf-8")
print("rapor.html yazıldı")
