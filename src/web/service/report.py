"""
Отчёты для сотрудников: PDF (для печати и подписи), Excel (для дальнейшей работы),
CSV и GeoJSON (для ГИС). Все значения считаются из контуров в пикселях и масштаба,
поэтому отчёт всегда совпадает с тем, что показано на сайте.
"""
import csv
import datetime as dt
import io
import json
from pathlib import Path

import cv2
import numpy as np

from . import pipeline

PALETTE = ["#8fc9a9", "#f2c879", "#9ec1e6", "#e8a3a3", "#c2b0e0", "#a6d6d0", "#f0b48c", "#bfd98f"]


# ---------------------------------------------------------------------------
# Форматирование (русские числа: запятая, пробел между разрядами)
# ---------------------------------------------------------------------------
def fnum(x, d=2):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def fmt_area(m2, unit="ga"):
    if unit == "m2":
        return f"{fnum(m2, 0)} м²"
    ha = m2 / 10000
    return f"{fnum(ha, 3 if ha < 0.1 else 2)} га"


def fmt_perim(m):
    return f"{fnum(m, 0)} м"


def gsd_source_text(src):
    return {"geotiff": "из GeoTIFF", "manual": "задан вручную", "line": "по линии на снимке",
            "width": "по ширине снимка", "dataset": "из описания набора данных"}.get(src, "значение по умолчанию, не подтверждено")


class Report:
    """Всё, что нужно для отчёта: поля, масштаб, подписи, настройки."""

    def __init__(self, job, state):
        self.job = job
        self.state = state or {}
        self.gsd = float(self.state.get("gsd") or job["gsd"])
        self.gsd_source = self.state.get("gsd_source") or job.get("gsd_source", "default")
        self.unit = "m2" if self.state.get("unit") == "m2" else "ga"
        excl = {int(i) for i in self.state.get("excluded", [])}
        self.excluded = excl
        self.fields = [f for f in job["fields"] if f["id"] not in excl]
        self.names = {int(k): str(v) for k, v in (self.state.get("names") or {}).items() if str(v).strip()}
        self.notes = {int(k): str(v) for k, v in (self.state.get("notes") or {}).items() if str(v).strip()}
        self.labels = {"num": True, "area": True, "perim": False}
        self.labels.update(self.state.get("labels") or {})
        self.object_name = str(self.state.get("object_name") or "").strip()
        self.operator = str(self.state.get("operator") or "").strip()
        self.comment = str(self.state.get("comment") or "").strip()
        self.summary = pipeline.summarize(job["fields"], self.gsd, excl)
        self.when = dt.datetime.now()

    def name(self, f):
        return self.names.get(f["id"]) or f"Участок {f['id']}"

    def rows(self):
        total = self.summary["area_m2"] or 1
        out = []
        for f in self.fields:
            a, p = pipeline.metrics(f, self.gsd)
            note = self.notes.get(f["id"], "")
            if f["border"]:
                note = (note + "; " if note else "") + "обрезано краем кадра, площадь неполная"
            out.append({"id": f["id"], "name": self.name(f), "area_m2": a, "perim_m": p,
                        "share": a / total * 100, "score": f["score"], "border": f["border"], "note": note})
        return out

    def file_stem(self):
        base = Path(self.job.get("filename") or "snimok").stem
        base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:40] or "snimok"
        return f"otchet_{base}_{self.when:%Y%m%d_%H%M}"

    def param_lines(self):
        p = self.job["params"]
        th = self.job.get("thresholds") or {}
        own = lambda k, v: f"{fnum(v, 2)}" + ("" if p.get(k) else " (подобран при обучении)")
        lines = [
            ("Модель", self.job["model_title"]),
            ("Порог «поле»", own("thr_extent", th.get("extent", 0.5))),
        ]
        if self.job.get("has_boundary", True):
            lines.append(("Порог «межа»", own("thr_boundary", th.get("boundary", 0.5))))
        lines += [
            ("Рабочее разрешение модели", f"{fnum(self.job.get('work_gsd') or 1, 2)} м/пикс., куски 512×512, "
                                          f"перекрытие {int(p['overlap'] * 100)}%"),
            ("Минимальная площадь поля", f"{fnum(p['min_area'], 0)} м²"),
            ("Максимальная площадь поля", "не ограничена" if not p["max_area"] else f"{fnum(p['max_area'], 0)} м²"),
            ("Минимальная ширина поля", "не ограничена" if not p["min_width"] else f"{fnum(p['min_width'], 1)} м"),
            ("Поля у края кадра", "исключены" if p["drop_border"] else "оставлены, отмечены в таблице"),
            ("Упрощение контуров", f"{fnum(p['simplify'], 1)} пикс."),
        ]
        return lines


# ---------------------------------------------------------------------------
# CSV, GeoJSON
# ---------------------------------------------------------------------------
def build_csv(r):
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(["№", "Название", "Площадь, га", "Площадь, м²", "Периметр, м", "Доля, %",
                "Уверенность модели", "У края кадра", "Примечание"])
    for x in r.rows():
        w.writerow([x["id"], x["name"], fnum(x["area_m2"] / 10000, 4).replace(" ", ""),
                    fnum(x["area_m2"], 1).replace(" ", ""), fnum(x["perim_m"], 1).replace(" ", ""),
                    fnum(x["share"], 1).replace(" ", ""), fnum(x["score"], 2),
                    "да" if x["border"] else "нет", x["note"]])
    return buf.getvalue().encode("utf-8-sig")


def _oriented(ring, ccw):
    a = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        a += x1 * y2 - x2 * y1
    return ring if (a > 0) == ccw else ring[::-1]


def build_geojson(r):
    geo = r.job.get("geo")
    if geo:
        (x0, y0), (sx, sy) = geo["origin"], geo["pixel_size"]
        conv = lambda px, py: [x0 + px * sx, y0 - py * sy]
        crs = f"urn:ogc:def:crs:EPSG::{geo['epsg']}" if geo.get("epsg") else None
    else:
        conv = lambda px, py: [px * r.gsd, -py * r.gsd]       # локальные метры от левого верхнего угла
        crs = None
    feats = []
    for f in r.fields:
        a, p = pipeline.metrics(f, r.gsd)
        polys = []
        for i, ring in enumerate(f["rings"]):
            pts = [conv(x, y) for x, y in ring]
            ring_o = _oriented(pts, ccw=(i == 0))
            polys.append(ring_o + [ring_o[0]])
        coords = polys
        feats.append({"type": "Feature", "properties": {
            "id": f["id"], "name": r.name(f), "area_ha": round(a / 10000, 4), "area_m2": round(a, 1),
            "perimeter_m": round(p, 1), "confidence": f["score"], "touches_border": f["border"],
            "note": r.notes.get(f["id"], "")}, "geometry": {"type": "Polygon", "coordinates": coords}})
    doc = {"type": "FeatureCollection", "features": feats}
    if crs:
        doc["crs"] = {"type": "name", "properties": {"name": crs}}
    else:
        doc["note"] = "Координаты в метрах от левого верхнего угла снимка (привязки к карте нет)"
    return json.dumps(doc, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------
def build_xlsx(r):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="1F5C4D")
    head_font = Font(bold=True, color="FFFFFF")
    thin = Side(style="thin", color="D0D5DA")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws = wb.active
    ws.title = "Поля"
    cols = ["№", "Название", "Площадь, га", "Площадь, м²", "Периметр, м", "Доля, %",
            "Уверенность модели", "У края кадра", "Примечание"]
    ws.append(cols)
    rows = r.rows()
    # Готовые числа вместо формул: файл, созданный openpyxl, не содержит рассчитанных значений формул,
    # и в режиме защищённого просмотра Excel показывает такие ячейки пустыми.
    tot_ha = sum(x["area_m2"] for x in rows) / 10000
    for i, x in enumerate(rows, start=2):
        share = x["area_m2"] / 10000 / tot_ha * 100 if tot_ha else 0
        ws.append([x["id"], x["name"], x["area_m2"] / 10000, x["area_m2"], x["perim_m"], share,
                   x["score"], "да" if x["border"] else "нет", x["note"]])
    last = len(rows) + 1
    tot = last + 1
    ws.cell(tot, 2, "Итого").font = Font(bold=True)
    for col, fmt in ((3, "0.00"), (4, "#,##0"), (5, "#,##0")):
        L = get_column_letter(col)
        c = ws.cell(tot, col, sum((ws.cell(i, col).value or 0) for i in range(2, last + 1)))
        c.font = Font(bold=True)
        c.number_format = fmt
    for i in range(2, last + 1):
        ws.cell(i, 3).number_format = "0.000"
        ws.cell(i, 4).number_format = "#,##0"
        ws.cell(i, 5).number_format = "#,##0"
        ws.cell(i, 6).number_format = "0.0"
        ws.cell(i, 7).number_format = "0.00"
    for c in range(1, len(cols) + 1):
        h = ws.cell(1, c)
        h.fill, h.font = head_fill, head_font
        h.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=1, max_row=tot, max_col=len(cols)):
        for c in row:
            c.border = border
    for col, wdt in zip("ABCDEFGHI", (6, 24, 14, 14, 14, 10, 20, 14, 50)):
        ws.column_dimensions[col].width = wdt
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:I{last}"

    sm = wb.create_sheet("Сводка", 0)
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
        ("Количество участков", len(rows)),
        ("Общая площадь, га", tot_ha),
        ("Общая площадь, м²", sum(x["area_m2"] for x in rows)),
        ("Средняя площадь участка, га", tot_ha / len(rows) if rows else 0),
        ("Наименьший участок, га", min(ha) if (ha := [x["area_m2"] / 10000 for x in rows]) else 0),
        ("Наибольший участок, га", max(ha) if ha else 0),
        ("Суммарный периметр, м", sum(x["perim_m"] for x in rows)),
        ("Исключено вручную", s["excluded"]),
        ("Участков, обрезанных краем кадра", sum(1 for x in rows if x["border"])),
        ("Уверенность модели (средняя, взвешенная по площади)",
         sum(x["area_m2"] * x["score"] for x in rows) / sum(x["area_m2"] for x in rows) if tot_ha else 0),
    ]
    for k, v in info:
        sm.append([k, v])
    sm.cell(len(info), 2).number_format = "0.00"
    sm["A1"].font = Font(bold=True, size=14)
    for row in range(2, len(info) + 1):
        sm.cell(row, 1).font = Font(bold=True)
        sm.cell(row, 2).alignment = Alignment(horizontal="left")
    for row, fmt in ((12, "0.00"), (13, "#,##0"), (14, "0.000"), (15, "0.000"), (16, "0.000"), (17, "#,##0")):
        sm.cell(row, 2).number_format = fmt
    if r.comment:
        sm.append([None, None])
        sm.append(["Комментарий", r.comment])
        sm.cell(sm.max_row, 1).font = Font(bold=True)
        sm.cell(sm.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    sm.column_dimensions["A"].width = 38
    sm.column_dimensions["B"].width = 60

    pr = wb.create_sheet("Параметры")
    pr.append(["Параметр", "Значение"])
    for k, v in r.param_lines():
        pr.append([k, v])
    pr.append([None, None])
    pr.append(["Примечание", "Площади и периметры получены автоматически по снимку и зависят от точности "
                             "модели и масштаба. Они ориентировочные и не заменяют кадастровых измерений."])
    for c in (1, 2):
        pr.cell(1, c).fill, pr.cell(1, c).font = head_fill, head_font
    pr.column_dimensions["A"].width = 34
    pr.column_dimensions["B"].width = 80
    pr.cell(pr.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _fonts():
    import matplotlib
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "RepFont" in pdfmetrics.getRegisteredFontNames():
        return
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("RepFont", str(d / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("RepFont-Bold", str(d / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("RepFont", normal="RepFont", bold="RepFont-Bold",
                                  italic="RepFont", boldItalic="RepFont-Bold")


def _hex(c):
    from reportlab.lib import colors
    return colors.HexColor(c)


def _nice_length(m):
    if m <= 0:
        return 1
    import math
    e = 10 ** math.floor(math.log10(m))
    for k in (5, 2, 1):
        if k * e <= m:
            return k * e
    return e


def overlay_png(r, max_side=1700):
    """Фото с контурами и номерами полей (для первой страницы PDF)."""
    img = cv2.imdecode(np.frombuffer(Path(r.job["preview"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    k = w / r.job["size"][1]
    if max(h, w) > max_side:
        sc = max_side / max(h, w)
        img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        k *= sc
        h, w = img.shape[:2]
    layer = img.copy()
    for f in r.fields:
        pts = [np.round(np.array(rg) * k).astype(np.int32) for rg in f["rings"]]
        col = tuple(int(PALETTE[(f["id"] - 1) % len(PALETTE)][i:i + 2], 16) for i in (5, 3, 1))
        cv2.fillPoly(layer, pts[:1], col)
        if len(pts) > 1:
            cv2.fillPoly(layer, pts[1:], (0, 0, 0))
    img = cv2.addWeighted(layer, 0.28, img, 0.72, 0)
    for f in r.fields:
        pts = [np.round(np.array(rg) * k).astype(np.int32) for rg in f["rings"]]
        cv2.polylines(img, pts, True, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(img, pts, True, (0, 215, 255), 1, cv2.LINE_AA)
    fs = max(0.6, w / 1100)
    for f in r.fields:
        txt = str(f["id"])
        x, y = int(f["label"][0] * k), int(f["label"][1] * k)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        org = (x - tw // 2, y + th // 2)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes(), w / h


def build_pdf(r):
    _fonts()
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.pdfgen.canvas import FILL_EVEN_ODD
    from reportlab.platypus import (Flowable, Image, KeepTogether, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    ink, muted, accent, line = _hex("#1d2530"), _hex("#667085"), _hex("#1f5c4d"), _hex("#d0d5da")
    st = {
        "title": ParagraphStyle("t", fontName="RepFont-Bold", fontSize=19, leading=23, textColor=ink),
        "sub": ParagraphStyle("s", fontName="RepFont", fontSize=10.5, leading=14, textColor=muted),
        "h2": ParagraphStyle("h2", fontName="RepFont-Bold", fontSize=12.5, leading=16, textColor=accent,
                             spaceBefore=6, spaceAfter=5, keepWithNext=1),
        "body": ParagraphStyle("b", fontName="RepFont", fontSize=9, leading=12.5, textColor=ink),
        "cell": ParagraphStyle("c", fontName="RepFont", fontSize=8.3, leading=10.5, textColor=ink),
        "cellb": ParagraphStyle("cb", fontName="RepFont-Bold", fontSize=8.3, leading=10.5, textColor=ink),
        "kpi_v": ParagraphStyle("kv", fontName="RepFont-Bold", fontSize=15, leading=18, textColor=accent,
                                alignment=TA_CENTER),
        "kpi_l": ParagraphStyle("kl", fontName="RepFont", fontSize=7.8, leading=10, textColor=muted,
                                alignment=TA_CENTER),
        "small": ParagraphStyle("sm", fontName="RepFont", fontSize=7.6, leading=10.2, textColor=muted),
    }
    P = lambda t, s="body": Paragraph(t.replace("&", "&amp;").replace("<", "&lt;"), st[s])

    class Scheme(Flowable):
        def __init__(self, width, height):
            super().__init__()
            self.width, self.height = width, height
            W, H = r.job["size"][1], r.job["size"][0]
            self.k = min(width / W, height / H)
            self.h = H * self.k
            self.w = W * self.k
            self.height = self.h

        def wrap(self, aw, ah):
            return self.width, self.h

        def draw(self):
            c, k, h = self.canv, self.k, self.h
            ox = (self.width - self.w) / 2
            c.setStrokeColor(line)
            c.setFillColor(colors.white)
            c.rect(ox, 0, self.w, h, stroke=1, fill=1)
            c.setLineJoin(1)
            for f in r.fields:
                path = c.beginPath()
                for rg in f["rings"]:
                    path.moveTo(ox + rg[0][0] * k, h - rg[0][1] * k)
                    for x, y in rg[1:]:
                        path.lineTo(ox + x * k, h - y * k)
                    path.close()
                c.setFillColor(_hex(PALETTE[(f["id"] - 1) % len(PALETTE)]))
                c.setStrokeColor(ink)
                c.setLineWidth(0.7)
                c.drawPath(path, stroke=1, fill=1, fillMode=FILL_EVEN_ODD)
            for f in r.fields:
                a, p = pipeline.metrics(f, r.gsd)
                lines = []
                wpt = f["width_px"] * k
                fs = min(11.0, max(6.5, wpt * 0.085))
                if r.labels.get("num") and wpt >= fs * 1.1:
                    lines.append(("RepFont-Bold", f"№{f['id']}"))
                if r.labels.get("area") and wpt >= fs * 3.0:
                    lines.append(("RepFont", fmt_area(a, r.unit)))
                if r.labels.get("perim") and wpt >= fs * 4.4:
                    lines.append(("RepFont", "P " + fmt_perim(p)))
                if not lines:
                    continue
                cx, cy = ox + f["label"][0] * k, h - f["label"][1] * k
                y0 = cy + (len(lines) - 1) * fs * 0.6 - fs * 0.3
                for i, (fn, tx) in enumerate(lines):
                    y = y0 - i * fs * 1.2
                    for mode, col, lw in ((1, colors.white, fs * 0.32), (2, ink, 0.05)):   # режим 2 сбрасывает режим 1 предыдущего прохода
                        c.setStrokeColor(col)
                        c.setFillColor(col)
                        c.setLineWidth(lw)
                        t = c.beginText()
                        t.setFont(fn, fs)
                        t.setTextRenderMode(mode)
                        t.setTextOrigin(cx - c.stringWidth(tx, fn, fs) / 2, y)
                        t.textOut(tx)
                        c.drawText(t)
            # масштабная линейка
            bar_m = _nice_length(self.w / k * r.gsd * 0.22)
            bar = bar_m / r.gsd * k
            bx, by = ox + 8, 10
            c.setStrokeColor(ink)
            c.setFillColor(ink)
            c.setLineWidth(1.4)
            c.line(bx, by, bx + bar, by)
            c.line(bx, by - 2.5, bx, by + 2.5)
            c.line(bx + bar, by - 2.5, bx + bar, by + 2.5)
            c.setFont("RepFont", 7.5)
            c.drawString(bx, by + 5, f"{fnum(bar_m, 0)} м")

    s = r.summary
    story = []
    story.append(P("Отчёт по анализу сельскохозяйственных полей", "title"))
    story.append(Spacer(1, 2 * mm))
    story.append(P(r.object_name or "Объект не указан", "sub"))
    story.append(Spacer(1, 5 * mm))

    info = [
        ["Дата", r.when.strftime("%d.%m.%Y %H:%M"), "Файл снимка", r.job.get("filename") or "—"],
        ["Оператор", r.operator or "—", "Размер снимка", f"{r.job['size'][1]} × {r.job['size'][0]} пикс."],
        ["Модель", r.job["model_title"], "Масштаб", f"{fnum(r.gsd, 3)} м/пикс. ({gsd_source_text(r.gsd_source)})"],
    ]
    it = Table([[P(a, "small"), P(b, "cell"), P(c, "small"), P(d, "cell")] for a, b, c, d in info],
               colWidths=[22 * mm, 56 * mm, 26 * mm, 74 * mm])
    it.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, line),
                            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [it, Spacer(1, 5 * mm)]

    kpis = [(str(s["count"]), "участков"), (fmt_area(s["area_m2"], r.unit), "общая площадь"),
            (fmt_area(s["mean_ha"] * 10000, r.unit), "средняя площадь"), (fmt_perim(s["perimeter_m"]), "суммарный периметр"),
            (fnum(s.get("confidence", 0), 2), "уверенность модели")]
    kt = Table([[Paragraph(v.replace(" ", "&nbsp;"), st["kpi_v"]) for v, _ in kpis],
                [Paragraph(l, st["kpi_l"]) for _, l in kpis]], colWidths=[36 * mm] * 5)
    kt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, line), ("INNERGRID", (0, 0), (-1, -1), 0.4, line),
                            ("BACKGROUND", (0, 0), (-1, -1), _hex("#f4f8f6")),
                            ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, 1), (-1, 1), 6)]))
    story += [kt, Spacer(1, 5 * mm)]

    story.append(P("Снимок с контурами полей", "h2"))
    png, ratio = overlay_png(r)
    iw = 178 * mm
    ih = min(iw / ratio, 108 * mm)
    story.append(Image(io.BytesIO(png), width=ih * ratio, height=ih))
    story.append(PageBreak())

    story.append(P("Схема участков", "h2"))
    story.append(Scheme(178 * mm, 150 * mm))
    story.append(Spacer(1, 2 * mm))
    shown = [t for t, key in (("№ — номер участка", "num"), (f"площадь, {'га' if r.unit == 'ga' else 'м²'}", "area"),
                              ("P — периметр, м", "perim")) if r.labels.get(key)]
    story.append(P("Обозначения: " + "; ".join(shown) + ". Очень мелкие участки подписаны только номером или без подписи, "
                   "их данные есть в таблице.", "small"))
    story.append(Spacer(1, 4 * mm))

    story.append(P("Таблица участков", "h2"))
    rows = r.rows()
    head = ["№", "Название", "Площадь", "Периметр", "Доля", "Примечание"]
    data = [[Paragraph(h, ParagraphStyle("th", parent=st["cellb"], textColor=colors.white)) for h in head]]
    for x in rows:
        data.append([P(str(x["id"]), "cell"), P(x["name"], "cell"), P(fmt_area(x["area_m2"], r.unit), "cell"),
                     P(fmt_perim(x["perim_m"]), "cell"), P(fnum(x["share"], 1) + " %", "cell"),
                     P(x["note"], "cell")])
    data.append([P("", "cell"), P("Итого", "cellb"), P(fmt_area(s["area_m2"], r.unit), "cellb"),
                 P(fmt_perim(s["perimeter_m"]), "cellb"), P("100 %" if rows else "", "cellb"), P("", "cell")])
    tb = Table(data, colWidths=[10 * mm, 38 * mm, 28 * mm, 25 * mm, 17 * mm, 60 * mm], repeatRows=1)
    ts = [("BACKGROUND", (0, 0), (-1, 0), accent), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, line), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LINEABOVE", (0, -1), (-1, -1), 1, ink)]
    for i in range(2, len(data) - 1, 2):
        ts.append(("BACKGROUND", (0, i), (-1, i), _hex("#f4f6f8")))
    tb.setStyle(TableStyle(ts))
    story.append(tb)
    if s["excluded"]:
        story += [Spacer(1, 2 * mm), P(f"Вручную исключено из отчёта участков: {s['excluded']}.", "small")]
    if s["border"]:
        story += [Spacer(1, 1 * mm), P(f"Участков, обрезанных краем кадра: {s['border']}. "
                                       "Их площадь и периметр указаны только для видимой части.", "small")]

    tail = [Spacer(1, 6 * mm), P("Параметры обработки", "h2")]
    pt = Table([[P(k, "small"), P(v, "cell")] for k, v in r.param_lines()], colWidths=[55 * mm, 123 * mm])
    pt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.3, line), ("TOPPADDING", (0, 0), (-1, -1), 2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    tail.append(pt)
    if r.comment:
        tail += [Spacer(1, 4 * mm), P("Комментарий", "h2"), P(r.comment, "body")]
    tail += [Spacer(1, 6 * mm), P("Площади и периметры получены автоматически по снимку нейросетью и зависят от "
                                   "точности модели и заданного масштаба. Значения ориентировочные и не заменяют "
                                   "кадастровых и геодезических измерений.", "small")]
    story.append(KeepTogether(tail))

    class Numbered(rl_canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                self.setFont("RepFont", 7.5)
                self.setFillColor(muted)
                self.drawString(16 * mm, 9 * mm, f"Отчёт сформирован автоматически {r.when:%d.%m.%Y %H:%M}")
                self.drawRightString(A4[0] - 16 * mm, 9 * mm, f"стр. {self._pageNumber} из {n}")
                super().showPage()
            super().save()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title="Отчёт по анализу полей", author=r.operator or "")
    doc.build(story, canvasmaker=Numbered)
    return buf.getvalue()


def _has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


def build_pdf_any(r):
    """PDF через reportlab, а если его нет - через matplotlib (service/report_lite.py)."""
    if _has("reportlab"):
        return build_pdf(r)
    from . import report_lite
    return report_lite.build_pdf(r)


def build_xlsx_any(r):
    """Excel через openpyxl, а если его нет - файл записывается напрямую (service/report_lite.py)."""
    if _has("openpyxl"):
        return build_xlsx(r)
    from . import report_lite
    return report_lite.build_xlsx(r)


BUILDERS = {"pdf": (build_pdf_any, "application/pdf", "pdf"),
            "xlsx": (build_xlsx_any, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
            "csv": (build_csv, "text/csv; charset=utf-8", "csv"),
            "geojson": (build_geojson, "application/geo+json", "geojson")}
