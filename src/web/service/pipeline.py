"""
Обработка снимка: модель курсовой находит поля и межи, затем считаются площадь и периметр.

Работа делится на два этапа, чтобы фильтры можно было менять мгновенно:
  1. process()        - тяжёлый этап: снимок приводится к 1 м/пикс. (на этом масштабе училась модель),
                        режется на куски 512x512, сеть выдаёт карты «поле» и «межа», из них собираются
                        отдельные поля (src/predict.py и src/postprocess.py - тот же код, что в курсовой);
  2. extract_fields() - лёгкий этап: контуры, площадь, периметр и фильтры (площадь, ширина, край кадра,
                        упрощение). Его можно повторять сколько угодно без повторного запуска модели.
"""
import time

import cv2
import numpy as np
from scipy import ndimage

from ... import config
from . import models

DEFAULTS = {
    "model": None,          # вариант модели; None = итоговая FB-UNet (или первая доступная)
    "thr_extent": None,     # порог «поле»; None = подобранный при обучении (из файла модели)
    "thr_boundary": None,   # порог «межа»; None = из файла модели
    "max_side": 2048,       # длинная сторона снимка после приведения к 1 м/пикс. (больше - медленнее)
    "overlap": 0.25,        # перекрытие кусков 512x512
    # фильтры
    "min_area": 500.0,      # м2
    "max_area": 0.0,        # м2, 0 = без ограничения
    "min_width": 0.0,       # м, 0 = без ограничения
    "drop_border": False,   # убирать поля, обрезанные краем кадра
    "simplify": 1.0,        # упрощение контура, пикс. исходного снимка
    "order": "area",        # нумерация: area (по убыванию площади) или reading (сверху вниз)
}

MODEL_KEYS = ("model", "thr_extent", "thr_boundary", "max_side", "overlap")


def clean_params(p):
    """Приводит параметры к числам и безопасным границам."""
    q = dict(DEFAULTS)
    q.update({k: v for k, v in (p or {}).items() if k in DEFAULTS and v is not None})
    f = lambda k, lo, hi: min(hi, max(lo, float(q[k])))
    q["model"] = q["model"] if q["model"] in config.VARIANTS else models.default_key()
    for k in ("thr_extent", "thr_boundary"):
        q[k] = None if q[k] in (None, "", 0, "0") else f(k, 0.05, 0.95)
    q["max_side"] = int(f("max_side", 512, 6000))
    q["overlap"] = f("overlap", 0.0, 0.5)
    q["min_area"] = f("min_area", 0, 1e9)
    q["max_area"] = f("max_area", 0, 1e11)
    q["min_width"] = f("min_width", 0, 1e5)
    q["simplify"] = f("simplify", 0, 50)
    q["drop_border"] = bool(q["drop_border"])
    q["order"] = q["order"] if q["order"] in ("area", "reading") else "area"
    return q


# ---------------------------------------------------------------------------
# Этап 1: модель
# ---------------------------------------------------------------------------
def process(rgb, params, gsd, progress=lambda f, msg: None):
    """Запускает модель по снимку (RGB). Возвращает «сырой» результат для extract_fields()."""
    from ...postprocess import parcels_from_probs
    from ...predict import predict_tiled, resample
    from ...utils import tile_positions

    p = clean_params(params)
    h0, w0 = rgb.shape[:2]
    notes = []
    model = models.get_model(p["model"])
    seg = model.ensure_loaded(lambda m: progress(0.03, m))
    work_gsd = float(getattr(seg, "work_gsd", config.WORK_GSD) or config.WORK_GSD)

    work, eff_gsd = resample(rgb, gsd, work_gsd, max_side=p["max_side"])
    s = (work.shape[1] / w0 + work.shape[0] / h0) / 2
    if abs(s - 1) > 0.01:
        if abs(eff_gsd - work_gsd) < 1e-6:
            notes.append(f"Перед обработкой снимок приведён к {work_gsd:g} м/пикс. (множитель {s:.2f}): "
                         "на таком масштабе училась модель.")
        else:
            notes.append(f"Снимок большой: для обработки он уменьшен до {max(work.shape[:2])} пикс. по длинной "
                         f"стороне (≈{eff_gsd:.2f} м/пикс. вместо {work_gsd:g}). Границы могут быть грубее; "
                         "предел меняется в параметрах «Обнаружение».")

    tile = config.TILE_SIZE
    stride = max(1, int(tile * (1 - p["overlap"])))
    H, W = max(tile, work.shape[0]), max(tile, work.shape[1])
    total = len(tile_positions(H, tile, stride)) * len(tile_positions(W, tile, stride))
    done = [0]

    def infer(tiles):
        done[0] += len(tiles)
        progress(0.08 + 0.82 * min(1.0, done[0] / max(1, total)),
                 f"Модель обрабатывает снимок: {min(done[0], total)} из {total} кусков 512×512")
        return seg.infer(tiles)

    t0 = time.time()
    progress(0.08, "Модель обрабатывает снимок...")
    pe, pb = predict_tiled(work, infer, tile=tile, overlap=p["overlap"])
    progress(0.92, "Собираю поля из карт «поле» и «межа»...")
    thr = getattr(seg, "thresholds", None) or {}
    te = p["thr_extent"] or thr.get("extent", 0.5)
    tb = p["thr_boundary"] or thr.get("boundary", 0.5)
    lab = parcels_from_probs(pe, pb, te, tb, 50)     # как на прежнем сайте и при оценке
    n = int(lab.max())
    scores = np.zeros(n + 1, np.float32)
    if n:
        scores[1:] = ndimage.mean(pe, labels=lab, index=np.arange(1, n + 1))
    else:
        notes.append("Модель не нашла ни одного поля. Проверь масштаб снимка или снизь порог «поле».")
    if pb is None:
        notes.append("У этой модели нет головы межей: соседние поля без видимой дороги между ними "
                     "могут слиться в один участок.")
    return {"lab": lab.astype(np.int32), "scores": scores, "scale": s, "size": (h0, w0),
            "pb": None if pb is None else pb.astype(np.float16),
            "model": p["model"], "tiles": total, "notes": notes, "work_gsd": eff_gsd,
            "thresholds": {"extent": round(float(te), 3), "boundary": round(float(tb), 3)},
            "seconds": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------
# Этап 2: поля, площадь, периметр
# ---------------------------------------------------------------------------
def _ring(contour, off, eps, scale):
    c = contour
    if eps > 0 and len(c) > 4:
        c = cv2.approxPolyDP(c, eps, True)
    if len(c) < 3:
        return None, 0.0
    peri = cv2.arcLength(c, True)
    pts = (c[:, 0, :].astype(np.float64) + off) / scale
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts], peri / scale


def extract_fields(raw, gsd, params):
    """Из карты номеров получает список полей. Размеры в списке - в пикселях исходного снимка."""
    p = clean_params(params)
    lab, s = raw["lab"], raw["scale"]
    hp, wp = lab.shape
    h0, w0 = raw["size"]
    gsd = float(gsd)
    eps = p["simplify"] * s
    fields = []
    objs = ndimage.find_objects(lab)
    for li, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        crop = np.pad((lab[sl] == li).astype(np.uint8), 1)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=4)
        for c in range(1, n):
            area_proc = int(stats[c, cv2.CC_STAT_AREA])
            area_px = area_proc / (s * s)
            area_m2 = area_px * gsd * gsd
            if area_m2 < p["min_area"] or (p["max_area"] > 0 and area_m2 > p["max_area"]):
                continue
            cm = (cc == c).astype(np.uint8)
            dt = cv2.distanceTransform(cm, cv2.DIST_L2, 3)
            width_px = 2 * float(dt.max()) / s
            if p["min_width"] > 0 and width_px * gsd < p["min_width"]:
                continue
            ox, oy = sl[1].start - 1, sl[0].start - 1
            bx, by = ox + stats[c, cv2.CC_STAT_LEFT], oy + stats[c, cv2.CC_STAT_TOP]
            bw, bh = stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
            border = bool(bx <= 0 or by <= 0 or bx + bw >= wp or by + bh >= hp)
            if border and p["drop_border"]:
                continue
            cnts, hier = cv2.findContours(cm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hier is None:
                continue
            hier = hier[0]
            outer = [i for i in range(len(cnts)) if hier[i][3] == -1]
            if not outer:
                continue
            o = max(outer, key=lambda i: len(cnts[i]))
            ring, peri = _ring(cnts[o], (ox, oy), eps, s)
            if ring is None:
                continue
            rings = [ring]
            for i in range(len(cnts)):
                if hier[i][3] == o and cv2.contourArea(cnts[i]) >= 40 and len(rings) < 21:
                    hr, _ = _ring(cnts[i], (ox, oy), eps, s)
                    if hr:
                        rings.append(hr)
            # подпись - в середине самой «широкой» части поля, но обязательно внутри него
            cand = np.argwhere(dt >= 0.92 * dt.max())
            my, mx = cand[np.argmin(((cand - cand.mean(axis=0)) ** 2).sum(axis=1))]
            fields.append({
                "rings": rings,
                "area_px": round(area_px, 1),
                "perim_px": round(peri, 1),
                "width_px": round(width_px, 1),
                "label": [round(float((mx + ox + 0.5) / s), 1), round(float((my + oy + 0.5) / s), 1)],
                "score": round(float(raw["scores"][li]), 3),
                "border": border,
            })
    if p["order"] == "reading":
        band = max(1.0, h0 / 6)
        fields.sort(key=lambda f: (int(f["label"][1] // band), f["label"][0]))
    else:
        fields.sort(key=lambda f: -f["area_px"])
    for i, f in enumerate(fields, start=1):
        f["id"] = i
    return fields


def metrics(f, gsd):
    """Площадь (м2) и периметр (м) поля при заданном масштабе."""
    return f["area_px"] * gsd * gsd, f["perim_px"] * gsd


def summarize(fields, gsd, excluded=()):
    use = [f for f in fields if f["id"] not in set(excluded)]
    areas = [f["area_px"] * gsd * gsd for f in use]
    perims = [f["perim_px"] * gsd for f in use]
    total = sum(areas)
    return {
        "count": len(use), "excluded": len(fields) - len(use),
        "area_m2": total, "area_ha": total / 10000,
        "mean_ha": (total / len(use) / 10000) if use else 0.0,
        "min_ha": (min(areas) / 10000) if use else 0.0,
        "max_ha": (max(areas) / 10000) if use else 0.0,
        "perimeter_m": sum(perims),
        "border": sum(1 for f in use if f["border"]),
        # уверенность модели по снимку: средняя вероятность «поле» внутри участков, взвешенная по площади
        "confidence": (sum(f["score"] * a for f, a in zip(use, areas)) / total) if total else 0.0,
    }
