"""
Из двух карт сети - отдельные поля.

Сеть выдаёт для каждого пикселя:
  p_extent   - вероятность «внутренняя часть поля»;
  p_boundary - вероятность «межа / край поля».

Отдельные поля собираются так:
  1. «ядро» = пиксели, где поле вероятно, а межа - нет;
  2. ядра разбиваются на связные области - каждая область = одно поле;
  3. совсем маленькие области (шум) отбрасываются;
  4. каждое поле расширяется на ширину межи, чтобы соседние поля
     сомкнулись по линии межи (в цели обучения межа была вырезана).

Для базовой модели без головы границ шаг 1 - просто p_extent > порога.

Проверка:  python -m src.postprocess
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import expand_labels

from . import config
from .metrics import boundary_of


def parcels_from_probs(p_extent, p_boundary=None, t_extent=0.5, t_boundary=0.5,
                       min_area=50, grow=None):
    """Карта отдельных полей: 0 - не поле, 1..N - номера полей."""
    core = p_extent > t_extent
    if p_boundary is not None:
        core &= p_boundary < t_boundary
    # 4-связность: поля, касающиеся только углом, считаются разными
    labels, n = ndimage.label(core, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    if n:
        areas = np.bincount(labels.ravel())
        small = areas < min_area
        small[0] = False
        labels[small[labels]] = 0
        labels = _renumber(labels)
    grow = config.BOUNDARY_WIDTH // 2 + 1 if grow is None else grow
    if grow > 0 and labels.max() > 0:
        labels = expand_labels(labels, distance=grow)
    return labels.astype(np.int32)


def _renumber(labels):
    ids, inv = np.unique(labels, return_inverse=True)
    inv = inv.reshape(labels.shape)
    return inv if ids[0] == 0 else inv + 1


def field_table(labels, gsd=None):
    """Таблица полей: номер, площадь, периметр, центр."""
    rows = []
    for i in range(1, int(labels.max()) + 1):
        mask = (labels == i).astype(np.uint8)
        area = int(mask.sum())
        if area == 0:
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = float(sum(cv2.arcLength(c, True) for c in cnts))
        ys, xs = np.nonzero(mask)
        row = {"поле": i, "площадь, пикс.": area, "периметр, пикс.": round(perim, 1),
               "центр (x, y)": f"{int(xs.mean())}, {int(ys.mean())}"}
        if gsd:
            row["площадь, га"] = round(area * gsd ** 2 / 10000, 3)
            row["периметр, м"] = round(perim * gsd, 1)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Отрисовка
# ---------------------------------------------------------------------------
def _palette(n, seed=7):
    rng = np.random.default_rng(seed)
    hsv = np.stack([rng.uniform(0, 179, n), rng.uniform(120, 230, n),
                    rng.uniform(170, 255, n)], axis=1).astype(np.uint8)
    return cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB)[0]


def field_contours(labels, smooth=0.8):
    """Контуры всех полей в виде ломаных (для рисования сглаженных линий).
    smooth - допуск упрощения в пикселях: убирает «лесенку» от пикселей."""
    polys = []
    for i in range(1, int(labels.max()) + 1):
        mask = (labels == i).astype(np.uint8)
        if not mask.any():
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if len(c) >= 3:
                polys.append(cv2.approxPolyDP(c, smooth, True))
    return polys


def draw_lines(image_rgb, labels, color=config.COLOR_BOUNDARY, thickness=None):
    """Межи и края полей тонкими сглаженными линиями прямо на фотографии.

    Под каждой линией - полупрозрачная тёмная обводка: линия видна и на
    светлом поле, и на тёмном лесе. Край самой фотографии не рисуется:
    поле, обрезанное рамкой кадра, на самом деле там не кончается.
    """
    out = image_rgb.astype(np.float32)
    h, w = labels.shape
    t = thickness or max(2, round(max(h, w) / 600))
    polys = field_contours(labels)
    if not polys:
        return image_rgb.copy()
    shadow = np.zeros((h, w), np.uint8)
    line = np.zeros((h, w), np.uint8)
    cv2.polylines(shadow, polys, True, 255, t + 3, cv2.LINE_AA)
    cv2.polylines(line, polys, True, 255, t, cv2.LINE_AA)
    m = t + 2                               # убираем линии вдоль рамки кадра
    for layer in (shadow, line):
        layer[:m, :] = 0
        layer[-m:, :] = 0
        layer[:, :m] = 0
        layer[:, -m:] = 0
    a = shadow[:, :, None] / 255.0 * 0.65
    out = out * (1 - a) + 15 * a
    a = line[:, :, None] / 255.0
    out = out * (1 - a) + np.array(color, np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_fill(image_rgb, labels, alpha=0.35, numbers=True):
    """Каждое поле полупрозрачно своим цветом + межи линиями + номера полей."""
    out = image_rgb.copy()
    n = int(labels.max())
    if n:
        colors = _palette(n + 1)
        overlay = out.copy()
        fg = labels > 0
        overlay[fg] = colors[labels[fg]]
        out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    out = draw_lines(out, labels)
    if numbers and n:
        h, w = labels.shape
        scale = max(0.4, max(h, w) / 1500)
        min_px = (h * w) / 1500                 # номер только на заметных полях
        for i in range(1, n + 1):
            ys, xs = np.nonzero(labels == i)
            if len(xs) < min_px:
                continue
            _text(out, str(i), (int(xs.mean()), int(ys.mean())), scale)
    return out


def draw_parcels(image_rgb, labels, alpha=0.35, numbers=True):
    """То же, что draw_fill (оставлено для совместимости)."""
    return draw_fill(image_rgb, labels, alpha, numbers)


def draw_error_map(pred_labels, gt_labels, image_rgb=None, alpha=0.5):
    """Карта ошибок: зелёный - верно найденное поле, красный - лишнее,
    синий - пропущенное. Сверху - эталонные межи (белым) и найденные (жёлтым)."""
    p, g = pred_labels > 0, gt_labels > 0
    canvas = np.zeros((*p.shape, 3), np.uint8)
    canvas[p & g] = config.COLOR_TP
    canvas[p & ~g] = config.COLOR_FP
    canvas[~p & g] = config.COLOR_FN
    if image_rgb is not None:
        canvas = cv2.addWeighted(canvas, alpha, image_rgb, 1 - alpha, 0)
    canvas = draw_lines(canvas, gt_labels, color=(255, 255, 255))
    return draw_lines(canvas, pred_labels)


def draw_boundary_map(p_boundary, image_rgb=None):
    """Тепловая карта вероятности межи (что «видит» голова границ)."""
    heat = cv2.applyColorMap((np.clip(p_boundary, 0, 1) * 255).astype(np.uint8),
                             cv2.COLORMAP_INFERNO)[:, :, ::-1]
    if image_rgb is not None:
        heat = cv2.addWeighted(heat, 0.75, image_rgb, 0.25, 0)
    return heat


def _text(img, text, pos, scale):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x = int(np.clip(pos[0] - tw // 2, 1, img.shape[1] - tw - 3))
    y = int(np.clip(pos[1] + th // 2, th + 3, img.shape[0] - 3))
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Самопроверка
# ---------------------------------------------------------------------------
def _self_test():
    print("Самопроверка сборки полей\n")
    from .ai4b import make_targets
    from .metrics import image_metrics

    gt = np.zeros((200, 200), np.int32)
    gt[20:100, 20:100] = 1
    gt[20:100, 100:180] = 2           # вплотную к полю 1 - между ними межа
    gt[120:180, 30:170] = 3
    ext, bnd = make_targets(gt)

    # «идеальная сеть»: вероятности = цели
    labels = parcels_from_probs(ext.astype(float), bnd.astype(float), min_area=10)
    m = image_metrics(labels, gt)
    print(f"  найдено полей: {labels.max()} (ожидалось 3)")
    print(f"  IoU {m['iou']:.3f}, Boundary F1 {m['bf1']:.3f}, HD {m['hd']:.1f}")
    ok = labels.max() == 3 and m["iou"] > 0.97 and m["bf1"] > 0.97

    # базовая модель без карты границ: поля 1 и 2 сливаются
    merged = parcels_from_probs((gt > 0).astype(float), None, min_area=10, grow=0)
    m2 = image_metrics(merged, gt)
    print(f"  без карты границ: полей {merged.max()} (сливаются), Boundary F1 {m2['bf1']:.3f}")
    ok &= merged.max() == 2

    # шум: мелкие ложные пятна отбрасываются
    noisy = ext.astype(float).copy()
    noisy[190:193, 5:8] = 1
    lab3 = parcels_from_probs(noisy, bnd.astype(float), min_area=50)
    print(f"  с шумовым пятном 3x3: полей {lab3.max()} (ожидалось 3)")
    ok &= lab3.max() == 3

    rows = field_table(labels, gsd=1.0)
    print(f"  таблица: поле 1 - {rows[0]['площадь, га']} га, периметр {rows[0]['периметр, м']} м")

    img = np.full((200, 200, 3), 120, np.uint8)
    vis = draw_parcels(img, labels)
    err = draw_error_map(merged, gt, img)
    ok &= vis.shape == (200, 200, 3) and err.shape == (200, 200, 3)
    print("\nПроверка пройдена." if ok else "\nПроверка НЕ пройдена.")
    return ok


if __name__ == "__main__":
    _self_test()
