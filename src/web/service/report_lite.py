"""
Запасные отчёты PDF и Excel без дополнительных библиотек.

Обычно PDF собирается библиотекой reportlab, а Excel - openpyxl. Если их нет и поставить не удаётся
(например, pip не может скачать пакеты), сайт использует этот модуль:
  - PDF рисуется через matplotlib (он нужен проекту и так);
  - файл Excel (.xlsx) записывается напрямую: это zip-архив с XML-файлами по стандарту Office Open XML;
    итоги в нём записаны готовыми числами, а не формулами (см. USE_FORMULAS).
Содержание отчётов то же: сводка, снимок с контурами, схема с подписями, таблица участков, параметры.
"""
import io
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from . import pipeline

A4 = (8.27, 11.69)                         # дюймы
INK, MUTED, ACCENT, LINE = "#1d2530", "#667085", "#1f5c4d", "#d0d5da"
DISCLAIMER = ("Площади и периметры получены автоматически по снимку нейросетью и зависят от точности модели и "
              "заданного масштаба. Значения ориентировочные и не заменяют кадастровых и геодезических измерений.")


# ---------------------------------------------------------------------------
# PDF через matplotlib
# ---------------------------------------------------------------------------
def _wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(str(text), width)) if text else ""


def build_pdf(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MPath

    from .report import PALETTE, fmt_area, fmt_perim, fnum, gsd_source_text, overlay_png, _nice_length

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})
    pages = []

    def page():
        fig = plt.figure(figsize=A4)
        pages.append(fig)
        return fig

    s = r.summary
    # ---- страница 1: шапка, сводка, снимок с контурами
    fig = page()
    fig.text(0.07, 0.95, "Отчёт по анализу сельскохозяйственных полей", fontsize=17, weight="bold", va="top")
    fig.text(0.07, 0.915, r.object_name or "Объект не указан", fontsize=10.5, color=MUTED, va="top")
    info = [("Дата", f"{r.when:%d.%m.%Y %H:%M}"), ("Файл снимка", r.job.get("filename") or "—"),
            ("Оператор", r.operator or "—"), ("Размер снимка", f"{r.job['size'][1]} × {r.job['size'][0]} пикс."),
            ("Модель", r.job["model_title"]), ("Масштаб", f"{fnum(r.gsd, 3)} м/пикс. ({gsd_source_text(r.gsd_source)})")]
    y = 0.88
    for i in range(0, len(info), 2):
        for j, (k, v) in enumerate(info[i:i + 2]):
            x = 0.07 + j * 0.45
            fig.text(x, y, k, fontsize=7.5, color=MUTED, va="top")
            fig.text(x + 0.11, y, _wrap(v, 42), fontsize=8, va="top")
        y -= 0.024
    kpis = [(str(s["count"]), "участков"), (fmt_area(s["area_m2"], r.unit), "общая площадь"),
            (fmt_area(s["mean_ha"] * 10000, r.unit), "средняя площадь"),
            (fmt_perim(s["perimeter_m"]), "суммарный периметр"),
            (fnum(s.get("confidence", 0), 2), "уверенность модели")]
    kw, kx, ky = 0.86 / len(kpis), 0.07, y - 0.075
    for i, (v, lab) in enumerate(kpis):
        fig.patches.append(Rectangle((kx + i * kw, ky), kw, 0.065, transform=fig.transFigure,
                                     facecolor="#f4f8f6", edgecolor=LINE, lw=0.6))
        fig.text(kx + (i + 0.5) * kw, ky + 0.04, v, ha="center", fontsize=13, weight="bold", color=ACCENT)
        fig.text(kx + (i + 0.5) * kw, ky + 0.013, lab, ha="center", fontsize=7.5, color=MUTED)
    fig.text(0.07, ky - 0.025, "Снимок с контурами полей", fontsize=12, weight="bold", color=ACCENT, va="top")
    import cv2
    png, ratio = overlay_png(r)
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    top, bottom = ky - 0.05, 0.06
    hmax = top - bottom
    w_fig = 0.86
    h_fig = min(hmax, w_fig / ratio * A4[0] / A4[1])
    w_fig = h_fig * ratio * A4[1] / A4[0]
    ax = fig.add_axes([0.5 - w_fig / 2, top - h_fig, w_fig, h_fig])
    ax.imshow(img)
    ax.axis("off")

    # ---- страница 2: схема
    fig = page()
    fig.text(0.07, 0.95, "Схема участков", fontsize=12, weight="bold", color=ACCENT, va="top")
    W, H = r.job["size"][1], r.job["size"][0]
    ratio = W / H
    w_fig, h_fig = 0.86, 0.86 / ratio * A4[0] / A4[1]
    if h_fig > 0.78:
        h_fig = 0.78
        w_fig = h_fig * ratio * A4[1] / A4[0]
    ax = fig.add_axes([0.5 - w_fig / 2, 0.92 - h_fig, w_fig, h_fig])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(LINE)
    k_pt = w_fig * A4[0] * 72 / W                       # пунктов на пиксель снимка
    for f in r.fields:
        verts, codes = [], []
        for n, rg in enumerate(f["rings"]):
            rg = list(rg)
            area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(rg, rg[1:] + rg[:1]))
            if (n == 0) != (area2 > 0):                 # внешний контур и дыры - в разные стороны
                rg = rg[::-1]
            verts += rg + [rg[0]]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(rg) - 1) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=PALETTE[(f["id"] - 1) % len(PALETTE)],
                               edgecolor=INK, lw=0.7))
    for f in r.fields:
        a, p = pipeline.metrics(f, r.gsd)
        wpt = f["width_px"] * k_pt
        fs = min(11.0, max(6.0, wpt * 0.085))
        lines = []
        if r.labels.get("num") and wpt >= fs * 1.1:
            lines.append((f"№{f['id']}", "bold"))
        if r.labels.get("area") and wpt >= fs * 3.0:
            lines.append((fmt_area(a, r.unit), "normal"))
        if r.labels.get("perim") and wpt >= fs * 4.2:
            lines.append((f"P {fmt_perim(p)}", "normal"))
        if lines:
            ax.text(f["label"][0], f["label"][1], "\n".join(t for t, _ in lines), ha="center", va="center",
                    fontsize=fs, color=INK, weight="bold" if len(lines) == 1 and lines[0][1] == "bold" else "normal",
                    linespacing=1.15)
    # масштабная линейка
    target_m = W * r.gsd * 0.2
    L = _nice_length(target_m)
    Lpx = L / r.gsd
    x0, y0 = W * 0.03, H * 0.965
    ax.plot([x0, x0 + Lpx], [y0, y0], color=INK, lw=2.5, solid_capstyle="butt")
    ax.text(x0 + Lpx / 2, y0 - H * 0.012, f"{fnum(L, 0)} м", ha="center", va="bottom", fontsize=8)
    shown = [t for t, key in (("№ — номер участка", "num"), (f"площадь, {'га' if r.unit == 'ga' else 'м²'}", "area"),
                              ("P — периметр, м", "perim")) if r.labels.get(key)]
    fig.text(0.07, 0.92 - h_fig - 0.02, _wrap("Обозначения: " + "; ".join(shown) + ". Очень мелкие участки подписаны "
                                              "только номером или без подписи, их данные есть в таблице.", 120),
             fontsize=7.5, color=MUTED, va="top")

    # ---- таблица участков (по 32 строки на страницу)
    rows = r.rows()
    head = ["№", "Название", "Площадь", "Периметр", "Доля", "Примечание"]
    body = [[str(x["id"]), _wrap(x["name"], 24), fmt_area(x["area_m2"], r.unit), fmt_perim(x["perim_m"]),
             fnum(x["share"], 1) + " %", _wrap(x["note"], 34)] for x in rows]
    total = ["", "Итого", fmt_area(s["area_m2"], r.unit), fmt_perim(s["perimeter_m"]), "100 %" if rows else "", ""]
    nlines = lambda row: max(str(c).count("\n") + 1 for c in row)
    chunks, cur, used = [], [], 0                     # не больше ~32 строк текста на страницу
    for row in body:
        if cur and used + nlines(row) > 32:
            chunks.append(cur)
            cur, used = [], 0
        cur.append(row)
        used += nlines(row)
    chunks.append(cur)
    for ci, chunk in enumerate(chunks):
        fig = page()
        fig.text(0.07, 0.95, "Таблица участков" + (f" (продолжение)" if ci else ""), fontsize=12, weight="bold",
                 color=ACCENT, va="top")
        data = chunk + ([total] if ci == len(chunks) - 1 else [])
        lines = [1] + [nlines(row) for row in data]
        h = min(0.84, 0.024 * sum(lines) + 0.01)
        ax = fig.add_axes([0.07, 0.92 - h, 0.86, h])
        ax.axis("off")
        if data:
            t = ax.table(cellText=data, colLabels=head, loc="upper left", cellLoc="left",
                         colWidths=[0.06, 0.24, 0.15, 0.14, 0.09, 0.32])
            t.auto_set_font_size(False)
            t.set_fontsize(7.8)
            t.scale(1, 1.35)
            for (ri, cj), cell in t.get_celld().items():
                cell.set_height(cell.get_height() * lines[ri])
                cell.get_text().set_va("center")
                cell.set_edgecolor(LINE)
                cell.set_linewidth(0.4)
                if ri == 0:
                    cell.set_facecolor(ACCENT)
                    cell.get_text().set_color("white")
                    cell.get_text().set_weight("bold")
                elif ci == len(chunks) - 1 and ri == len(data):
                    cell.get_text().set_weight("bold")
                elif ri % 2 == 0:
                    cell.set_facecolor("#f4f6f8")
        notes = []
        if ci == len(chunks) - 1:
            if s["excluded"]:
                notes.append(f"Вручную исключено из отчёта участков: {s['excluded']}.")
            if s["border"]:
                notes.append(f"Участков, обрезанных краем кадра: {s['border']}. Их площадь и периметр указаны "
                             "только для видимой части.")
        if notes:
            fig.text(0.07, 0.92 - h - 0.02, _wrap(" ".join(notes), 120), fontsize=7.5, color=MUTED, va="top")

    # ---- параметры, комментарий, оговорка
    fig = page()
    fig.text(0.07, 0.95, "Параметры обработки", fontsize=12, weight="bold", color=ACCENT, va="top")
    y = 0.915
    for k, v in r.param_lines():
        fig.text(0.07, y, k, fontsize=8, color=MUTED, va="top")
        txt = _wrap(v, 78)
        fig.text(0.36, y, txt, fontsize=8.3, va="top")
        y -= 0.022 * (txt.count("\n") + 1) + 0.006
    if r.comment:
        y -= 0.02
        fig.text(0.07, y, "Комментарий", fontsize=12, weight="bold", color=ACCENT, va="top")
        y -= 0.03
        txt = _wrap(r.comment, 110)
        fig.text(0.07, y, txt, fontsize=9, va="top")
        y -= 0.02 * (txt.count("\n") + 1)
    fig.text(0.07, y - 0.03, _wrap(DISCLAIMER, 120), fontsize=7.5, color=MUTED, va="top")

    buf = io.BytesIO()
    with PdfPages(buf, metadata={"Title": "Отчёт по анализу полей", "Author": r.operator or ""}) as pdf:
        for i, fg in enumerate(pages, 1):
            fg.text(0.07, 0.025, f"Отчёт сформирован автоматически {r.when:%d.%m.%Y %H:%M}", fontsize=7, color=MUTED)
            fg.text(0.93, 0.025, f"стр. {i} из {len(pages)}", fontsize=7, color=MUTED, ha="right")
            pdf.savefig(fg)
            plt.close(fg)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Excel (.xlsx) без openpyxl
# ---------------------------------------------------------------------------
# стили: 0 обычный, 1 шапка (белый жирный на зелёном), 2 жирный, 3 «0.000», 4 «#,##0», 5 «0.0», 6 «0.00»,
#        7 жирный «0.00», 8 жирный «#,##0», 9 заголовок 14pt, 10 перенос текста
_STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="4"><numFmt numFmtId="164" formatCode="0.000"/><numFmt numFmtId="165" formatCode="#,##0"/>
<numFmt numFmtId="166" formatCode="0.0"/><numFmt numFmtId="167" formatCode="0.00"/></numFmts>
<fonts count="4"><font><sz val="11"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="14"/><name val="Calibri"/></font></fonts>
<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF1F5C4D"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border>
<border><left style="thin"><color rgb="FFD0D5DA"/></left><right style="thin"><color rgb="FFD0D5DA"/></right>
<top style="thin"><color rgb="FFD0D5DA"/></top><bottom style="thin"><color rgb="FFD0D5DA"/></bottom><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="11">
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1"/>
<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
<xf numFmtId="166" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
<xf numFmtId="167" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
<xf numFmtId="167" fontId="2" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1"/>
<xf numFmtId="165" fontId="2" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1"/>
<xf numFmtId="0" fontId="3" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


# Формулы в запасном файле выключены: в «Защищённом просмотре» Excel не пересчитывает формулы и может
# показать такие ячейки пустыми. Поэтому записываются готовые числа (они совпадают с тем, что дали бы формулы).
USE_FORMULAS = False


def _col(n):
    s = ""
    n += 1
    while n:
        n, rem = divmod(n - 1, 26)
        s = chr(65 + rem) + s
    return s


def _cell(ref, v, style=0):
    """v: число, строка, None или ("=формула", готовое значение) - значение видно и до пересчёта."""
    st = f' s="{style}"' if style else ""
    if v is None:
        return f'<c r="{ref}"{st}/>'
    if isinstance(v, tuple) and len(v) > 1 and v[1] is not None and not USE_FORMULAS:
        v = v[1]                    # готовое число вместо формулы: видно в любом просмотрщике
    if isinstance(v, tuple):
        f = f"<f>{escape(v[0].lstrip('='))}</f>"
        val = v[1] if len(v) > 1 else None
        if val is None:
            return f'<c r="{ref}"{st}>{f}</c>'
        if isinstance(val, str):
            return f'<c r="{ref}" t="str"{st}>{f}<v>{escape(val)}</v></c>'
        return f'<c r="{ref}"{st}>{f}<v>{float(val):.10g}</v></c>'
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return f'<c r="{ref}"{st}><v>{float(v):.10g}</v></c>'
    return f'<c r="{ref}" t="inlineStr"{st}><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'


def _sheet(rows, widths, styles=None, freeze=False, autofilter=None):
    """rows: список строк (списков значений); styles: {(строка, столбец): стиль}, нумерация с 0."""
    styles = styles or {}
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">']
    if freeze:
        out.append('<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
                   'state="frozen"/></sheetView></sheetViews>')
    out.append("<cols>" + "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>'
                                  for i, w in enumerate(widths)) + "</cols><sheetData>")
    for ri, row in enumerate(rows):
        cells = "".join(_cell(f"{_col(ci)}{ri + 1}", v, styles.get((ri, ci), 0)) for ci, v in enumerate(row))
        out.append(f'<row r="{ri + 1}">{cells}</row>')
    out.append("</sheetData>")
    if autofilter:
        out.append(f'<autoFilter ref="{autofilter}"/>')
    out.append("</worksheet>")
    return "".join(out)


def build_xlsx(r):
    from .report import gsd_source_text

    # лист «Поля»
    rows = r.rows()
    n = len(rows)
    last = n + 1
    head = ["№", "Название", "Площадь, га", "Площадь, м²", "Периметр, м", "Доля, %",
            "Уверенность модели", "У края кадра", "Примечание"]
    data = [head]
    st = {(0, c): 1 for c in range(len(head))}
    tot_m2 = sum(x["area_m2"] for x in rows) or 1
    ha = [x["area_m2"] / 10000 for x in rows]
    sum_ha, sum_m2, sum_p = sum(ha), sum(x["area_m2"] for x in rows), sum(x["perim_m"] for x in rows)
    for i, x in enumerate(rows, start=2):
        data.append([x["id"], x["name"], x["area_m2"] / 10000, x["area_m2"], x["perim_m"],
                     (f"=C{i}/SUM($C$2:$C${last})*100", x["area_m2"] / tot_m2 * 100), x["score"],
                     "да" if x["border"] else "нет", x["note"]])
        for c, s in ((2, 3), (3, 4), (4, 4), (5, 5), (6, 6)):
            st[(i - 1, c)] = s
    data.append([None, "Итого", (f"=SUM(C2:C{max(last, 2)})", sum_ha), (f"=SUM(D2:D{max(last, 2)})", sum_m2),
                 (f"=SUM(E2:E{max(last, 2)})", sum_p), None, None, None, None])
    tr = len(data) - 1
    st.update({(tr, 1): 2, (tr, 2): 7, (tr, 3): 8, (tr, 4): 8})
    fields = _sheet(data, [6, 24, 14, 14, 14, 10, 20, 14, 50], st, freeze=True)

    # лист «Сводка»
    L = max(last, 2)
    s = r.summary
    info = [
        ("Отчёт по анализу сельскохозяйственных полей", None),
        ("Объект", r.object_name or "—"),
        ("Дата", r.when.strftime("%d.%m.%Y %H:%M")),
        ("Оператор", r.operator or "—"),
        ("Файл снимка", r.job.get("filename") or "—"),
        ("Размер снимка", f"{r.job['size'][1]} × {r.job['size'][0]} пикс."),
        ("Масштаб, м/пикс.", r.gsd),
        ("Источник масштаба", gsd_source_text(r.gsd_source)),
        ("Модель", r.job["model_title"]),
        (None, None),
        ("Количество участков", (f"=COUNT(Поля!A2:A{L})", n)),
        ("Общая площадь, га", (f"=SUM(Поля!C2:C{L})", sum_ha)),
        ("Общая площадь, м²", (f"=SUM(Поля!D2:D{L})", sum_m2)),
        ("Средняя площадь участка, га", (f"=IFERROR(AVERAGE(Поля!C2:C{L}),0)", sum_ha / n if n else 0)),
        ("Наименьший участок, га", (f"=IFERROR(MIN(Поля!C2:C{L}),0)", min(ha) if ha else 0)),
        ("Наибольший участок, га", (f"=IFERROR(MAX(Поля!C2:C{L}),0)", max(ha) if ha else 0)),
        ("Суммарный периметр, м", (f"=SUM(Поля!E2:E{L})", sum_p)),
        ("Исключено вручную", s["excluded"]),
        ("Участков, обрезанных краем кадра", (f'=COUNTIF(Поля!H2:H{L},"да")', sum(1 for x in rows if x["border"]))),
        ("Уверенность модели (средняя, взвешенная по площади)",
         (f"=IFERROR(SUMPRODUCT(Поля!C2:C{L},Поля!G2:G{L})/SUM(Поля!C2:C{L}),0)",
          sum(h * x["score"] for h, x in zip(ha, rows)) / sum_ha if sum_ha else 0)),
    ]
    if r.comment:
        info += [(None, None), ("Комментарий", r.comment)]
    sst = {(0, 0): 9}
    fmt = {11: 6, 12: 4, 13: 3, 14: 3, 15: 3, 16: 4, 19: 6}
    for i, (k, v) in enumerate(info):
        if i and k:
            sst[(i, 0)] = 2
            sst[(i, 1)] = fmt.get(i, 10 if k == "Комментарий" else 0)
    summary = _sheet([list(x) for x in info], [38, 60], sst)

    # лист «Параметры»
    prm = [["Параметр", "Значение"]] + [[k, v] for k, v in r.param_lines()] + [[None, None], ["Примечание", DISCLAIMER]]
    pst = {(0, 0): 1, (0, 1): 1, (len(prm) - 1, 1): 10}
    params = _sheet(prm, [34, 80], pst)

    names = ["Сводка", "Поля", "Параметры"]
    sheets = [summary, fields, params]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(len(sheets))) + "</Types>")
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                   '</Relationships>')
        z.writestr("xl/workbook.xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{nm}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, nm in enumerate(names))
                   + '</sheets><calcPr calcId="191029"/></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                             for i in range(len(sheets)))
                   + f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
                   '</Relationships>')
        z.writestr("xl/styles.xml", _STYLES)
        for i, sh in enumerate(sheets):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", sh)
    return buf.getvalue()
