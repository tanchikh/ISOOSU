"""
Обработка снимка любого размера и масштаба.

1. Снимок пересчитывается в рабочее разрешение модели (1 м/пиксель) по GSD:
   снимок дрона 0.05 м/пиксель уменьшается в 20 раз. Модель училась на 1 м,
   и на другом масштабе текстуры полей выглядят для неё иначе.
2. Снимок режется на фрагменты 512x512 с перекрытием 25%, каждый проходит
   через сеть, вероятности склеиваются с весами (окно Ханна) - без швов.
3. Из карт «поле» и «межа» собираются отдельные поля (postprocess.py).
4. Если есть эталонная разметка - считаются все метрики.

    python -m src.predict --image снимок.jpg --gsd 0.1
    python -m src.predict --self-test        # проверка без нейросети
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .metrics import image_metrics
from .postprocess import (draw_boundary_map, draw_error_map, draw_fill, draw_lines,
                          field_table, parcels_from_probs)
from .utils import imread, imwrite, tile_positions

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ---------------------------------------------------------------------------
# Склейка фрагментов (без PyTorch - проверяется отдельно)
# ---------------------------------------------------------------------------
def _hann(size):
    line = np.hanning(size + 2)[1:-1]
    return np.maximum(np.outer(line, line), 1e-3).astype(np.float32)


def predict_tiled(image_rgb, infer, tile=config.TILE_SIZE, overlap=0.25, batch=4):
    """infer(тайлы N x H x W x 3 uint8) -> (p_extent N x H x W, p_boundary или None)."""
    h, w = image_rgb.shape[:2]
    img = np.pad(image_rgb, ((0, max(0, tile - h)), (0, max(0, tile - w)), (0, 0)), mode="reflect")
    H, W = img.shape[:2]
    stride = max(1, int(tile * (1 - overlap)))
    wmap = _hann(tile)
    acc_e = np.zeros((H, W), np.float32)
    acc_b = np.zeros((H, W), np.float32)
    norm = np.zeros((H, W), np.float32)
    coords = [(y, x) for y in tile_positions(H, tile, stride) for x in tile_positions(W, tile, stride)]
    has_b = True
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        pe, pb = infer(np.stack([img[y:y + tile, x:x + tile] for y, x in chunk]))
        has_b = pb is not None
        for k, (y, x) in enumerate(chunk):
            acc_e[y:y + tile, x:x + tile] += pe[k] * wmap
            if has_b:
                acc_b[y:y + tile, x:x + tile] += pb[k] * wmap
            norm[y:y + tile, x:x + tile] += wmap
    pe = (acc_e / norm)[:h, :w]
    pb = (acc_b / norm)[:h, :w] if has_b else None
    return pe, pb


# ---------------------------------------------------------------------------
# Нейросеть
# ---------------------------------------------------------------------------
class Segmenter:
    """Загруженная модель. PyTorch импортируется только здесь."""

    def __init__(self, checkpoint=None, device=None):
        try:
            import torch

            from .fbnet import build_model
        except ImportError as e:
            raise ImportError("Не установлен PyTorch: pip install -r requirements.txt") from e
        path = Path(checkpoint) if checkpoint else default_checkpoint()
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"Не найден файл модели в {config.MODELS_DIR}. Скачай обученные модели "
                "из Kaggle и положи файлы *.pt в папку models.")
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location=self.device)
        self.variant = ckpt.get("variant", config.DEFAULT_VARIANT)
        self.model = build_model(self.variant, pretrained=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        self.thresholds = ckpt.get("thresholds", {"extent": 0.5, "boundary": 0.5})
        self.work_gsd = ckpt.get("work_gsd", config.WORK_GSD)
        val = ckpt.get("val", {})
        self.info = {
            "файл": path.name,
            "вариант": config.VARIANTS.get(self.variant, {}).get("title", self.variant),
            "эпоха": ckpt.get("epoch"),
            "параметров": f"{ckpt.get('params', 0):,}".replace(",", " "),
            "IoU (проверка)": _r(val.get("iou")),
            "Boundary F1 (проверка)": _r(val.get("bf1")),
            "устройство": str(self.device),
        }

    def infer(self, tiles):
        torch = self.torch
        x = (tiles.astype(np.float32) - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
        with torch.no_grad():
            out = self.model(x)
            pe = torch.sigmoid(out["extent"])[:, 0].float().cpu().numpy()
            pb = (torch.sigmoid(out["boundary"])[:, 0].float().cpu().numpy()
                  if "boundary" in out else None)
        return pe, pb


def _r(v, n=4):
    return None if v is None else round(float(v), n)


def available_checkpoints():
    """Обученные модели в папке models, в порядке вариантов из config."""
    found = {p.stem: p for p in config.MODELS_DIR.glob("*.pt")}
    return [(v, found[v]) for v in config.VARIANTS if v in found]


def default_checkpoint():
    ck = dict(available_checkpoints())
    if config.DEFAULT_VARIANT in ck:
        return ck[config.DEFAULT_VARIANT]
    return next(iter(ck.values()), None)


# ---------------------------------------------------------------------------
# Разбор снимка целиком
# ---------------------------------------------------------------------------
def resample(image_rgb, gsd, work_gsd=config.WORK_GSD, max_side=2048):
    """Пересчёт снимка в рабочее разрешение. Возвращает снимок и итоговый GSD."""
    h, w = image_rgb.shape[:2]
    scale = (gsd / work_gsd) if gsd else 1.0
    if max(h, w) * scale > max_side:                    # очень большой снимок - ограничиваем
        scale = max_side / max(h, w)
    if abs(scale - 1) < 0.01:
        return image_rgb, (gsd or work_gsd)
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image_rgb, size, interpolation=interp), (gsd or work_gsd) / scale


DISPLAY_MAX = 1200      # длинная сторона картинки на сайте, пикселей
DISPLAY_UPSCALE = 2.5   # во сколько раз максимум увеличивать маленькие снимки


def display_size(h, w, max_side=DISPLAY_MAX, max_up=DISPLAY_UPSCALE):
    """Размер показа: большие фото уменьшаются, маленькие (512x512) - увеличиваются,
    чтобы межи можно было нарисовать тонкими линиями."""
    s = min(max_side / max(h, w), max_up)
    return max(1, round(h * s)), max(1, round(w * s))


def _resize_photo(img, size):
    h, w = size
    up = w > img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)


def _resize_labels(labels, size):
    h, w = size
    return cv2.resize(labels.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)


def analyze(image_rgb, infer, gsd=None, gt_parcels=None, thresholds=None,
            min_area=50, work_gsd=config.WORK_GSD):
    """Полный разбор снимка.

    Сеть работает в рабочем разрешении (1 м/пикс), а все картинки для показа
    строятся на ИСХОДНОЙ фотографии в экранном разрешении: фото масштабируется
    плавно, а межи рисуются поверх уже в этом разрешении - тонкими линиями.

    Виды (res["images"]):
      lines    - межи на фото;
      fill     - межи + поля, раскрашенные своим цветом, с номерами;
      photo    - исходное фото без разметки;
      boundary - карта вероятности межи (что «видит» голова границ);
      gt       - эталонные межи на фото (если есть эталон);
      errors   - карта ошибок (если есть эталон).
    """
    thresholds = thresholds or {"extent": 0.5, "boundary": 0.5}
    t0 = time.time()
    work, eff_gsd = resample(image_rgb, gsd, work_gsd)
    pe, pb = predict_tiled(work, infer)
    parcels = parcels_from_probs(pe, pb, thresholds["extent"], thresholds["boundary"], min_area)
    seconds = time.time() - t0

    size = display_size(*image_rgb.shape[:2])
    photo = _resize_photo(image_rgb, size)              # исходное фото, не рабочая копия
    lab = _resize_labels(parcels, size)
    images = {
        "lines": draw_lines(photo, lab),
        "fill": draw_fill(photo, lab),
        "photo": photo,
    }
    if pb is not None:
        pb_disp = cv2.resize(pb.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        images["boundary"] = draw_boundary_map(pb_disp, photo)

    res = {
        "work_size": f"{work.shape[1]}x{work.shape[0]}",
        "input_size": f"{image_rgb.shape[1]}x{image_rgb.shape[0]}",
        "display_size": f"{size[1]}x{size[0]}",
        "work_gsd": round(eff_gsd, 4),
        "seconds": round(seconds, 2),
        "fields": int(parcels.max()),
        "table": field_table(parcels, eff_gsd),
        "images": images,
        "parcels": parcels,
        "metrics": None,
    }
    if gt_parcels is not None:
        gt = _resize_labels(gt_parcels, work.shape[:2])     # метрики - в рабочем разрешении
        res["metrics"] = image_metrics(parcels, gt, gsd=eff_gsd)
        gt_disp = _resize_labels(gt_parcels, size)
        images["gt"] = draw_lines(photo, gt_disp, color=(255, 255, 255))
        images["errors"] = draw_error_map(lab, gt_disp, photo)
    area_ha = sum(r.get("площадь, га", 0) for r in res["table"])
    res["summary"] = {
        "полей найдено": res["fields"],
        "общая площадь полей, га": round(area_ha, 2),
        "рабочее разрешение": f"{eff_gsd:.2f} м/пикс",
        "время обработки, с": res["seconds"],
    }
    return res


def read_reference_mask(data_or_path):
    """Эталонная маска, загруженная пользователем -> карта полей.

    Поддерживаются:
      - номера полей (0 - не поле, 1, 2, 3... - поля), PNG 8/16 бит или TIFF;
      - бинарная маска (0 и 255) - тогда межи между соседними полями не видны,
        и граничные метрики оценивают только внешний край массива полей;
      - цветная маска, где каждое поле своим цветом, а «не поле» - чёрное.
    """
    from scipy import ndimage

    if isinstance(data_or_path, (str, Path)):
        data = np.fromfile(str(data_or_path), np.uint8)
    else:
        data = np.frombuffer(data_or_path, np.uint8)
    arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if arr is None:
        try:
            import io
            import tifffile
            arr = tifffile.imread(io.BytesIO(data.tobytes()))
        except Exception:
            raise ValueError("Не удалось прочитать эталонную маску (нужен PNG или TIFF)")
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim == 3:
        if np.all(arr[:, :, 0] == arr[:, :, 1]) and np.all(arr[:, :, 1] == arr[:, :, 2]):
            arr = arr[:, :, 0]
        else:                                          # цветная: каждый цвет - поле
            flat = arr.reshape(-1, 3).astype(np.int64)
            code = flat[:, 0] * 65536 + flat[:, 1] * 256 + flat[:, 2]
            ids, inv = np.unique(code, return_inverse=True)
            lab = inv.reshape(arr.shape[:2]).astype(np.int32)
            if ids[0] == 0:                            # чёрный = не поле
                return lab
            return lab + 1
    vals = np.unique(arr)
    if len(vals) <= 2:                                 # бинарная маска
        lab, _ = ndimage.label(arr > 0)
        return lab.astype(np.int32)
    ids, inv = np.unique(arr, return_inverse=True)
    lab = inv.reshape(arr.shape).astype(np.int32)
    return lab if ids[0] == 0 else lab + 1


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--gsd", type=float, default=None)
    ap.add_argument("--mask", default=None, help="эталонная маска для метрик")
    ap.add_argument("--model", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return _self_test()
    if not a.image:
        ap.error("укажи --image или --self-test")
    seg = Segmenter(a.model)
    img = imread(a.image)[:, :, ::-1].copy()
    gt = read_reference_mask(a.mask) if a.mask else None
    r = analyze(img, seg.infer, a.gsd, gt, seg.thresholds, work_gsd=seg.work_gsd)
    out = config.RESULTS_DIR / f"{Path(a.image).stem}_fields.png"
    imwrite(out, r["images"]["lines"][:, :, ::-1])
    print(r["summary"])
    if r["metrics"]:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r["metrics"].items()})
    print("Результат:", out)


def _self_test():
    """Склейка, пересчёт масштаба и разбор - с заглушкой вместо сети."""
    print("Проверка обработки снимка (без нейросети)\n")
    from .ai4b import make_targets

    gt = np.zeros((900, 1300), np.int32)
    gt[100:450, 100:640] = 1
    gt[100:450, 640:1200] = 2
    gt[520:850, 200:1100] = 3
    ext, bnd = make_targets(gt)
    stack = np.stack([ext, bnd, np.zeros_like(ext)], axis=2).astype(np.uint8) * 255

    def fake_infer(tiles):
        """Заглушка: «предсказывает» то, что зашито в каналы снимка."""
        return tiles[..., 0] / 255.0, tiles[..., 1] / 255.0

    pe, pb = predict_tiled(stack, fake_infer)
    agree = ((pe > 0.5) == (ext > 0)).mean()
    print(f"  склейка 1300x900: совпадение с эталоном {agree * 100:.2f} % (ожидается 100 %)")
    ok = agree > 0.999

    r = analyze(stack, fake_infer, gsd=1.0, gt_parcels=gt)
    m = r["metrics"]
    print(f"  полей найдено {r['fields']} (ожидалось 3); IoU {m['iou']:.3f}; "
          f"BF1 {m['bf1']:.3f}; HD95 {m['hd95']:.1f}")
    ok &= r["fields"] == 3 and m["bf1"] > 0.95

    # снимок «с дрона»: 0.25 м/пиксель -> уменьшается в 4 раза
    big = cv2.resize(stack, (5200, 3600), interpolation=cv2.INTER_NEAREST)
    big_gt = cv2.resize(gt, (5200, 3600), interpolation=cv2.INTER_NEAREST)
    r2 = analyze(big, fake_infer, gsd=0.25, gt_parcels=big_gt)
    print(f"  снимок 5200x3600 при GSD 0.25: рабочий размер {r2['work_size']}, "
          f"полей {r2['fields']}, BF1 {r2['metrics']['bf1']:.3f}")
    ok &= r2["work_size"] == "1300x900" and r2["fields"] == 3
    a1 = r["table"][0]["площадь, га"]
    a2 = r2["table"][0]["площадь, га"]
    print(f"  площадь поля 1: {a1} га и {a2} га (должны совпасть - GSD учтён)")
    ok &= abs(a1 - a2) / a1 < 0.02

    print("\nПроверка пройдена." if ok else "\nПроверка НЕ пройдена.")
    return ok


if __name__ == "__main__":
    main()
