"""
Метрики качества.

Пиксельные (по маске «поле / не поле»):
    IoU                  = TP / (TP + FP + FN)
    Pixel Accuracy       = доля верно классифицированных пикселей
    Mean Pixel Accuracy  = среднее по классам доли верных пикселей класса
                           (recall «поля» и recall «не поля» пополам)
    Dice                 = 2TP / (2TP + FP + FN)

Граничные (по контурам отдельных полей):
    Boundary F1 (BF)     - точность и полнота нахождения границ с допуском
                           tol пикселей (Csurka и др., 2013)
    Hausdorff Distance   - наибольшее расстояние между предсказанной
                           и эталонной границей (худший случай)
    HD95                 - 95-й перцентиль тех же расстояний: устойчив
                           к единичным выбросам

Все функции принимают «карты полей»: 0 - не поле, 1, 2, 3... - номера полей.
Бинарная маска (0/1) - частный случай: одно большое «поле».

Проверка на примерах с известным ответом:  python -m src.metrics
"""
import numpy as np
from scipy import ndimage

from . import config


# ---------------------------------------------------------------------------
# Границы
# ---------------------------------------------------------------------------
def boundary_of(labels):
    """Пиксели границы для карты полей.

    Граница - пиксель поля, у которого хотя бы один из 4 соседей принадлежит
    другому полю или «не полю». Край самого снимка границей не считается:
    поле, обрезанное рамкой кадра, на самом деле там не кончается.
    """
    lab = np.asarray(labels)
    b = np.zeros(lab.shape, bool)
    # сравниваем с соседом сверху, снизу, слева, справа (без зацикливания по краю)
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    return b & (lab > 0)


def _distance_to(mask):
    """Для каждого пикселя - точное евклидово расстояние до ближайшего True."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return ndimage.distance_transform_edt(~mask)


def boundary_scores(pred_labels, gt_labels, tol=config.BF_TOLERANCE):
    """Boundary F1, Хаусдорф и HD95 для одного снимка (в пикселях).

    Возвращает словарь: bf_precision, bf_recall, bf1, hd, hd95.
    Если границ нет ни там, ни там - всё идеально (bf1 = 1, hd = 0).
    Если границы есть только с одной стороны - bf1 = 0, hd = nan
    (расстояние до пустого множества не определено, такой снимок
    в среднее по hd не входит, но учитывается отдельно).
    """
    bp, bg = boundary_of(pred_labels), boundary_of(gt_labels)
    n_p, n_g = int(bp.sum()), int(bg.sum())
    if n_p == 0 and n_g == 0:
        return {"bf_precision": 1.0, "bf_recall": 1.0, "bf1": 1.0, "hd": 0.0, "hd95": 0.0}
    if n_p == 0 or n_g == 0:
        return {"bf_precision": 0.0, "bf_recall": 0.0, "bf1": 0.0,
                "hd": float("nan"), "hd95": float("nan")}

    d_to_gt = _distance_to(bg)[bp]     # от каждого предсказанного пикселя до эталона
    d_to_pred = _distance_to(bp)[bg]   # от каждого эталонного пикселя до предсказания

    precision = float((d_to_gt <= tol).mean())   # сколько предсказанной границы «попало»
    recall = float((d_to_pred <= tol).mean())    # сколько эталонной границы найдено
    bf1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    hd = float(max(d_to_gt.max(), d_to_pred.max()))
    hd95 = float(max(np.percentile(d_to_gt, 95), np.percentile(d_to_pred, 95)))
    return {"bf_precision": precision, "bf_recall": recall, "bf1": bf1, "hd": hd, "hd95": hd95}


# ---------------------------------------------------------------------------
# Пиксельные метрики
# ---------------------------------------------------------------------------
class ConfusionMatrix:
    """Матрица ошибок 2x2: строки - истинный класс, столбцы - предсказанный."""

    def __init__(self, n_classes=2, ignore_index=config.IGNORE_INDEX):
        self.n = n_classes
        self.ignore = ignore_index
        self.matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    def update(self, true, pred):
        true = np.asarray(true).ravel()
        pred = np.asarray(pred).ravel()
        keep = (true != self.ignore) & (true < self.n)
        idx = true[keep].astype(np.int64) * self.n + pred[keep].astype(np.int64)
        self.matrix += np.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def scores(self):
        m = self.matrix.astype(np.float64)
        tp = np.diag(m)
        fp = m.sum(axis=0) - tp
        fn = m.sum(axis=1) - tp
        total = m.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            iou = tp / (tp + fp + fn)
            dice = 2 * tp / (2 * tp + fp + fn)
            class_acc = tp / (tp + fn)            # доля верных пикселей каждого класса
        return {
            "iou": _f(iou[1]),                    # IoU класса «поле»
            "miou": _f(np.nanmean(iou)),          # среднее по двум классам
            "dice": _f(dice[1]),
            "pixel_accuracy": _f(tp.sum() / total) if total else float("nan"),
            "mean_pixel_accuracy": _f(np.nanmean(class_acc)),
        }


def _f(x):
    return float(x) if np.isfinite(x) else float("nan")


# ---------------------------------------------------------------------------
# Всё сразу: для одного снимка и для набора снимков
# ---------------------------------------------------------------------------
def image_metrics(pred_labels, gt_labels, tol=config.BF_TOLERANCE, gsd=None):
    """Все метрики для одного снимка. gsd - метров на пиксель (для HD в метрах)."""
    cm = ConfusionMatrix()
    cm.update((np.asarray(gt_labels) > 0).astype(np.uint8),
              (np.asarray(pred_labels) > 0).astype(np.uint8))
    out = cm.scores()
    out.update(boundary_scores(pred_labels, gt_labels, tol))
    if gsd:
        out["hd_m"] = out["hd"] * gsd
        out["hd95_m"] = out["hd95"] * gsd
    out["fields_pred"] = int(len(np.unique(pred_labels[pred_labels > 0])))
    out["fields_true"] = int(len(np.unique(gt_labels[gt_labels > 0])))
    return out


class MetricAccumulator:
    """Копит метрики по выборке.

    Пиксельные метрики считаются по общей матрице ошибок (как принято),
    граничные - усредняются по снимкам.
    """

    def __init__(self, tol=config.BF_TOLERANCE):
        self.tol = tol
        self.cm = ConfusionMatrix()
        self.per_image = []

    def update(self, pred_labels, gt_labels):
        self.cm.update((np.asarray(gt_labels) > 0).astype(np.uint8),
                       (np.asarray(pred_labels) > 0).astype(np.uint8))
        self.per_image.append(boundary_scores(pred_labels, gt_labels, self.tol))

    def result(self, gsd=None):
        out = self.cm.scores()
        for key in ("bf_precision", "bf_recall", "bf1"):
            out[key] = float(np.mean([r[key] for r in self.per_image])) if self.per_image else float("nan")
        hd = [r["hd"] for r in self.per_image if np.isfinite(r["hd"])]
        hd95 = [r["hd95"] for r in self.per_image if np.isfinite(r["hd95"])]
        out["hd"] = float(np.mean(hd)) if hd else float("nan")
        out["hd95"] = float(np.mean(hd95)) if hd95 else float("nan")
        out["hd_undefined"] = len(self.per_image) - len(hd)   # снимки без границ с одной стороны
        out["images"] = len(self.per_image)
        if gsd:
            out["hd_m"] = out["hd"] * gsd
            out["hd95_m"] = out["hd95"] * gsd
        return out


METRIC_NAMES = {
    "iou": "IoU (поле)",
    "miou": "mIoU",
    "pixel_accuracy": "Pixel Accuracy",
    "mean_pixel_accuracy": "Mean Pixel Accuracy",
    "dice": "Dice",
    "bf1": "Boundary F1",
    "bf_precision": "BF: точность",
    "bf_recall": "BF: полнота",
    "hd": "Hausdorff, пикс.",
    "hd95": "HD95, пикс.",
    "hd_m": "Hausdorff, м",
    "hd95_m": "HD95, м",
}


# ---------------------------------------------------------------------------
# Самопроверка: случаи, где ответ считается вручную
# ---------------------------------------------------------------------------
def _self_test():
    ok = True

    def check(name, got, expect, eps=1e-6):
        nonlocal ok
        good = abs(got - expect) <= eps
        ok &= good
        print(f"  {'OK ' if good else 'ОШИБКА'} {name}: {got:.4f} (ожидалось {expect:.4f})")

    print("1) Квадрат 40x40, предсказание сдвинуто на 3 пикселя вправо")
    gt = np.zeros((100, 100), np.int32)
    gt[30:70, 30:70] = 1
    pred = np.zeros_like(gt)
    pred[30:70, 33:73] = 1
    m = image_metrics(pred, gt, tol=3)
    # пересечение 40x37 = 1480, объединение 40x43 = 1720
    check("IoU", m["iou"], 1480 / 1720)
    check("Dice", m["dice"], 2 * 1480 / (1600 + 1600))
    # всего 10000 пикселей, ошибок 2 * 120 = 240
    check("Pixel Accuracy", m["pixel_accuracy"], (10000 - 240) / 10000)
    # recall поля 1480/1600, recall фона (8400-120)/8400
    check("Mean Pixel Accuracy", m["mean_pixel_accuracy"], (1480 / 1600 + 8280 / 8400) / 2)
    check("Hausdorff = сдвиг", m["hd"], 3.0)
    check("Boundary F1 при допуске 3", m["bf1"], 1.0)
    m2 = image_metrics(pred, gt, tol=1)
    print(f"  при допуске 1 Boundary F1 падает: {m2['bf1']:.3f} (должно быть < 1)")
    ok &= m2["bf1"] < 1

    print("2) Идеальное совпадение + одна далёкая ложная точка-поле")
    gt = np.zeros((200, 200), np.int32)
    gt[20:120, 20:120] = 1
    pred = gt.copy()
    pred[180:183, 180:183] = 2          # маленькое ложное «поле» далеко от всех
    m = image_metrics(pred, gt, tol=2)
    print(f"  Hausdorff = {m['hd']:.1f} (большой - реагирует на выброс)")
    print(f"  HD95      = {m['hd95']:.1f} (маленький - выброс отброшен)")
    ok &= m["hd"] > 50 and m["hd95"] < 5

    print("3) Два соседних поля, разделённых межой: граница между ними учитывается")
    gt = np.zeros((60, 60), np.int32)
    gt[10:50, 10:29] = 1
    gt[10:50, 31:50] = 2
    merged = np.zeros_like(gt)
    merged[10:50, 10:50] = 1            # сеть «слила» два поля в одно
    good = image_metrics(gt, gt)
    bad = image_metrics(merged, gt)
    print(f"  Boundary F1: правильно разделённые {good['bf1']:.3f}, слитые {bad['bf1']:.3f}")
    print(f"  IoU:         правильно разделённые {good['iou']:.3f}, слитые {bad['iou']:.3f}")
    print("  (IoU почти не видит слияния полей, Boundary F1 - видит; поэтому нужны обе)")
    ok &= good["bf1"] == 1.0 and bad["bf1"] < 0.95

    print("4) Край снимка не считается границей")
    full = np.ones((50, 50), np.int32)
    ok &= not boundary_of(full).any()
    print(f"  граничных пикселей у поля во весь кадр: {int(boundary_of(full).sum())} (ожидалось 0)")

    print("\nПроверка пройдена." if ok else "\nПроверка НЕ пройдена.")
    return ok


if __name__ == "__main__":
    _self_test()
