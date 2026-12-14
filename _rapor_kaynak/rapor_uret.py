"""ozet.json'dan rapor.html üret. PDF için: rapor_pdf.cmd"""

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


TEMPLATE = (HERE / "rapor_sablon.html").read_text(encoding="utf-8")
html = (TEMPLATE
        .replace("{{F1_TABLOSU}}", f1_table())
        .replace("{{BOLGESEL_TABLOSU}}", regional_table())
        .replace("{{KAZANC_TABLOSU}}", gain_table())
        .replace("{{ESLESME_008}}", paired_sentence(0.08))
        .replace("{{ESLESME_012}}", paired_sentence(0.12))
        .replace("{{ESLESME_BOLGESEL}}", paired_sentence(0.12, "Bölgesel")))
(HERE / "rapor.html").write_text(html, encoding="utf-8")
print("rapor.html yazıldı")
