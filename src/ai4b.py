"""
Датасет AI4Boundaries (ортофото 1 м/пиксель): скачивание, чтение, подготовка целей.

Разметка в датасете - GeoTIFF из 4 слоёв. По описанию авторов это маска полей,
маска границ, карта расстояний и нумерация полей (у каждого поля свой номер).
В статье порядок первого слоя описан противоречиво, поэтому слои здесь
не берутся «по номеру», а определяются по содержимому (inspect_label).

Из нумерации полей строятся две цели для сети:
  boundary - межи и края полей (толщиной BOUNDARY_WIDTH пикселей);
  extent   - внутренняя часть полей БЕЗ межи.
Благодаря тому, что межа вырезана из extent, соседние поля в цели
не соприкасаются, и каждое поле - отдельная связная область.

Проверка без датасета:  python -m src.ai4b --self-test
Проверка на скачанном:  python -m src.ai4b --inspect
"""
import csv
import hashlib
import random
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from . import config
from .metrics import boundary_of
from .utils import read_tiff, to_uint8_rgb

IMG_SUFFIX = "_ortho_1m_512.tif"
LBL_SUFFIX = "_ortholabel_1m_512.tif"


# ---------------------------------------------------------------------------
# Скачивание
# ---------------------------------------------------------------------------
def download(url, dest):
    """Скачивает файл с выводом прогресса. Повторно не качает."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  уже скачан: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def progress(block, size, total):
        if total > 0 and block % 200 == 0:
            print(f"\r  {dest.name}: {block * size / 2**30:5.2f} из {total / 2**30:.2f} ГБ", end="")

    urllib.request.urlretrieve(url, tmp, progress)
    tmp.rename(dest)
    print()
    return dest


def download_and_extract(root=config.AI4B_DIR, keep_zip=False):
    """Скачивает orthos.zip (~5.6 ГБ) и файл разбиения, распаковывает."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    download(config.AI4B_SPLIT_URL, root / "split.csv")
    if any(root.rglob("*" + IMG_SUFFIX)):
        print("  снимки уже распакованы")
        return root
    zpath = download(config.AI4B_ZIP_URL, root / "orthos.zip")
    print("  распаковка...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    if not keep_zip:
        zpath.unlink()   # экономим место на диске
    return root


# ---------------------------------------------------------------------------
# Список образцов и разбиение
# ---------------------------------------------------------------------------
def _norm_split(name):
    name = (name or "").strip().lower()
    if name.startswith("tr"):
        return "train"
    if name.startswith("va"):
        return "val"
    if name.startswith("te"):
        return "test"
    return None


def _hash_split(file_id):
    """Запасное разбиение 70/15/15, если файла split.csv нет.
    Хэш от имени даёт одинаковый результат на любом компьютере."""
    h = int(hashlib.md5(file_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def find_samples(root=config.AI4B_DIR):
    """Список словарей {id, image, label, split, country}."""
    root = Path(root)
    images = {p.name[: -len(IMG_SUFFIX)]: p for p in root.rglob("*" + IMG_SUFFIX)}
    labels = {p.name[: -len(LBL_SUFFIX)]: p for p in root.rglob("*" + LBL_SUFFIX)}

    splits = {}
    split_csv = root / "split.csv"
    if split_csv.exists():
        with open(split_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                s = _norm_split(row.get("split"))
                if s:
                    splits[row["file_id"].strip()] = s

    samples = []
    for fid in sorted(images.keys() & labels.keys()):
        split = splits.get(fid) or _hash_split(fid)
        samples.append({"id": fid, "image": images[fid], "label": labels[fid],
                        "split": split, "country": fid.split("_")[0]})
    return samples


# ---------------------------------------------------------------------------
# Разбор разметки
# ---------------------------------------------------------------------------
def inspect_label(label):
    """Определяет, какой слой разметки что содержит, по самим значениям.

    Возвращает словарь {"enum": номер слоя нумерации или None,
                        "binary": [номера бинарных слоёв], "float": [...],
                        "report": [описание каждого слоя]}
    """
    label = np.asarray(label)
    if label.ndim == 2:
        label = label[:, :, None]
    info = {"enum": None, "binary": [], "float": [], "report": []}
    best_unique = 2
    for i in range(label.shape[2]):
        band = np.nan_to_num(label[:, :, i].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        vals = np.unique(band)
        is_int = np.allclose(vals, np.round(vals))
        n = len(vals)
        if n <= 2 and set(np.round(vals).tolist()) <= {0, 1, 255}:
            kind = "бинарный"
            info["binary"].append(i)
        elif not is_int:
            kind = "дробный (карта расстояний)"
            info["float"].append(i)
        else:
            kind = f"целочисленный, {n} значений (нумерация полей)"
            if n > best_unique:
                best_unique, info["enum"] = n, i
        frac = float((band > 0).mean())
        info["report"].append(f"слой {i + 1}: {band.dtype}, мин {vals.min():g}, "
                              f"макс {vals.max():g}, ненулевых {frac:.1%} - {kind}")
    return info


def relabel(enum):
    """Перенумеровывает поля подряд 1..N (0 остаётся «не полем»)."""
    enum = np.asarray(enum)
    ids, inv = np.unique(enum, return_inverse=True)
    inv = inv.reshape(enum.shape).astype(np.int32)
    if ids.size and ids[0] <= 0:        # 0 (не поле) - самый маленький номер
        return inv
    return inv + 1                       # нулей нет: весь фрагмент - поля


def detect_layout(samples, n=40):
    """Определяет роли слоёв разметки один раз по нескольким образцам.

    На отдельном фрагменте может быть ровно одно поле, и тогда слой нумерации
    выглядит как бинарный. Поэтому решение принимается «голосованием»:
    слой нумерации - тот, что чаще всего содержит больше двух разных номеров.
    """
    votes, n_bands = {}, None
    step = max(1, len(samples) // n)
    for s in samples[::step][:n]:
        info = inspect_label(read_tiff(s["label"]))
        n_bands = len(info["report"])
        if info["enum"] is not None:
            votes[info["enum"]] = votes.get(info["enum"], 0) + 1
    enum = max(votes, key=votes.get) if votes else None
    return {"enum": enum, "bands": n_bands, "votes": votes}


def label_to_parcels(label, enum_band=None):
    """Разметка AI4Boundaries -> карта полей (0 - не поле, 1..N - поля).

    enum_band - номер слоя нумерации (из detect_layout). Если не задан,
    определяется по этому фрагменту.
    """
    label = np.asarray(label)
    if label.ndim == 2:
        label = label[:, :, None]
    if enum_band is None:
        enum_band = inspect_label(label)["enum"]
    if enum_band is not None and enum_band < label.shape[2]:
        band = np.nan_to_num(label[:, :, enum_band].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        band[band < 0] = 0                      # «нет данных» -> не поле
        return relabel(np.round(band).astype(np.int64))
    # запасной путь: нумерации нет - поля = связные области (маска полей
    # минус маска границ)
    info = inspect_label(label)
    bins = [label[:, :, i] > 0 for i in info["binary"]]
    if not bins:
        raise ValueError("В разметке не найдено ни нумерации полей, ни бинарных масок")
    bins.sort(key=lambda b: b.mean(), reverse=True)
    field = bins[0]
    thin = [b for b in bins[1:] if b.mean() < 0.5 * max(field.mean(), 1e-9)]
    if thin:                                  # самый «тонкий» слой - границы
        field = field & ~thin[-1]
    from scipy import ndimage
    lab, _ = ndimage.label(field)
    return lab.astype(np.int32)


def make_targets(parcels, width=config.BOUNDARY_WIDTH):
    """Карта полей -> цели для сети: extent (0/1) и boundary (0/1).

    boundary - граница каждого поля (и с «не полем», и с соседним полем),
               утолщённая до width пикселей: тонкую линию в 1 пиксель
               сети выучить очень трудно, а 3 пикселя - уже полоса.
    extent   - поле без полосы границы.
    """
    edge = boundary_of(parcels).astype(np.uint8)
    k = np.ones((width, width), np.uint8)
    boundary = cv2.dilate(edge, k) if width > 1 else edge
    extent = ((parcels > 0) & (boundary == 0)).astype(np.uint8)
    return extent, boundary.astype(np.uint8)


def load_sample(sample, enum_band=None):
    """Читает образец: снимок uint8 RGB (H, W, 3) и карту полей (H, W)."""
    image = to_uint8_rgb(read_tiff(sample["image"]))
    parcels = label_to_parcels(read_tiff(sample["label"]), enum_band)
    return image, parcels


# ---------------------------------------------------------------------------
# Аугментация (без сторонних библиотек: меньше риска поломки при обновлениях)
# ---------------------------------------------------------------------------
def augment(image, extent, boundary, crop=config.CROP_SIZE, rng=random,
            scale_range=(0.75, 1.33)):
    """Случайные преобразования для обучения.

    1. Масштаб 0.75-1.33: модель видит поля «как с разной высоты»,
       это помогает на снимках с GSD от ~0.75 до ~1.33 м.
    2. Случайный кроп crop x crop.
    3. Отражения и повороты на 90° - у вида сверху нет верха и низа.
    4. Яркость, контраст, насыщенность - разные погода, сезон, камера.
    Маски масштабируются ближайшим пикселем: номера классов нельзя усреднять.
    """
    s = rng.uniform(*scale_range)
    if abs(s - 1) > 0.02:
        h, w = image.shape[:2]
        size = (max(crop, round(w * s)), max(crop, round(h * s)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        extent = cv2.resize(extent, size, interpolation=cv2.INTER_NEAREST)
        boundary = cv2.resize(boundary, size, interpolation=cv2.INTER_NEAREST)

    h, w = image.shape[:2]
    y = rng.randint(0, max(0, h - crop))
    x = rng.randint(0, max(0, w - crop))
    image = image[y:y + crop, x:x + crop]
    extent = extent[y:y + crop, x:x + crop]
    boundary = boundary[y:y + crop, x:x + crop]

    if rng.random() < 0.5:
        image, extent, boundary = image[:, ::-1], extent[:, ::-1], boundary[:, ::-1]
    if rng.random() < 0.5:
        image, extent, boundary = image[::-1], extent[::-1], boundary[::-1]
    k = rng.randint(0, 3)
    if k:
        image, extent, boundary = (np.rot90(a, k) for a in (image, extent, boundary))

    image = np.ascontiguousarray(image)
    if rng.random() < 0.8:
        img = image.astype(np.float32)
        alpha = rng.uniform(0.8, 1.2)          # контраст
        beta = rng.uniform(-20, 20)            # яркость
        img = (img - 128) * alpha + 128 + beta
        if rng.random() < 0.5:                 # насыщенность
            gray = img.mean(axis=2, keepdims=True)
            img = gray + (img - gray) * rng.uniform(0.7, 1.3)
        image = np.clip(img, 0, 255).astype(np.uint8)
    return image, np.ascontiguousarray(extent), np.ascontiguousarray(boundary)


# ---------------------------------------------------------------------------
# Проверки
# ---------------------------------------------------------------------------
def _inspect(n=5):
    samples = find_samples()
    if not samples:
        print(f"В {config.AI4B_DIR} нет снимков. Сначала скачай датасет.")
        return
    from collections import Counter
    print(f"Найдено образцов: {len(samples)}")
    print("По выборкам:", dict(Counter(s["split"] for s in samples)))
    print("По странам:", dict(Counter(s["country"] for s in samples)))
    layout = detect_layout(samples)
    print("Роли слоёв разметки:", layout)
    for s in samples[:: max(1, len(samples) // n)][:n]:
        label = read_tiff(s["label"])
        image = read_tiff(s["image"])
        info = inspect_label(label)
        parcels = label_to_parcels(label, layout["enum"])
        ext, bnd = make_targets(parcels)
        print(f"\n{s['id']}: снимок {image.shape} {image.dtype}, разметка {label.shape}")
        for line in info["report"]:
            print("   ", line)
        print(f"    полей: {parcels.max()}, доля поля {(parcels > 0).mean():.1%}, "
              f"доля границ {bnd.mean():.1%}")


def _self_test():
    """Проверка на искусственной разметке, повторяющей формат AI4Boundaries."""
    print("Самопроверка разбора разметки\n")
    import tempfile

    import tifffile

    H = W = 128
    enum = np.zeros((H, W), np.int32)
    enum[10:60, 10:60] = 501          # глобальные номера полей, как в исходных данных
    enum[10:60, 60:110] = 777         # соседнее поле вплотную - межа между ними
    enum[70:120, 20:100] = 1203
    extent_band = (enum > 0).astype(np.float32)
    boundary_band = boundary_of(enum).astype(np.float32)
    dist_band = np.clip(np.random.rand(H, W).astype(np.float32), 0, 1)
    label = np.stack([extent_band, boundary_band, dist_band, enum.astype(np.float32)])

    ok = True
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "XX_1_ortholabel_1m_512.tif"
        tifffile.imwrite(p, label)                 # пишется как (4, H, W)
        arr = read_tiff(p)
        print(f"  прочитано: {arr.shape} (ожидалось ({H}, {W}, 4))")
        ok &= arr.shape == (H, W, 4)
        info = inspect_label(arr)
        for line in info["report"]:
            print("   ", line)
        print(f"  слой нумерации: {info['enum'] + 1 if info['enum'] is not None else None} (ожидалось 4)")
        ok &= info["enum"] == 3

        parcels = label_to_parcels(arr, info["enum"])
        print(f"  полей после перенумерации: {parcels.max()} (ожидалось 3)")
        ok &= parcels.max() == 3

        ext, bnd = make_targets(parcels)
        from scipy import ndimage
        n_comp = ndimage.label(ext)[1]
        print(f"  связных областей в extent: {n_comp} (ожидалось 3 - соседние поля разделены межой)")
        ok &= n_comp == 3
        print(f"  межа между соседними полями есть: {bool(bnd[30, 58:62].all())}")
        ok &= bool(bnd[30, 58:62].all())

        # фрагмент, где ровно одно поле с номером 1: слой нумерации похож на бинарный
        one = np.zeros((H, W), np.float32)
        one[20:100, 20:100] = 1
        lab1 = np.stack([one, boundary_of(one.astype(int)).astype(np.float32), dist_band, one])
        p1 = Path(d) / "XX_2_ortholabel_1m_512.tif"
        tifffile.imwrite(p1, lab1)
        # «нет данных» (NaN) в слое нумерации не должны стать полем
        nan_lab = label.copy()
        nan_lab[3, :5, :5] = np.nan
        p2 = Path(d) / "XX_3_ortholabel_1m_512.tif"
        tifffile.imwrite(p2, nan_lab)
        par2 = label_to_parcels(read_tiff(p2), 3)
        print(f"  NaN в разметке: полей {par2.max()}, угол 5x5 - не поле: {bool((par2[:5, :5] == 0).all())}")
        ok &= par2.max() == 3 and bool((par2[:5, :5] == 0).all())

        samples = [{"label": p}, {"label": p1}]
        layout = detect_layout(samples)
        print(f"  роли слоёв по голосованию: слой нумерации {layout['enum'] + 1} (ожидалось 4)")
        ok &= layout["enum"] == 3
        par1 = label_to_parcels(read_tiff(p1), layout["enum"])
        print(f"  фрагмент с одним полем: полей {par1.max()} (ожидалось 1)")
        ok &= par1.max() == 1

    img = np.random.randint(0, 255, (512, 512, 3), np.uint8)
    e = np.zeros((512, 512), np.uint8)
    e[100:300, 100:300] = 1
    b = boundary_of(e).astype(np.uint8)
    ai, ae, ab = augment(img, e, b, rng=random.Random(0))
    print(f"  аугментация: {ai.shape}, маски {ae.shape}, значения масок {sorted(np.unique(ae))}")
    ok &= ai.shape == (config.CROP_SIZE, config.CROP_SIZE, 3) and set(np.unique(ae)) <= {0, 1}

    print("\nПроверка пройдена." if ok else "\nПроверка НЕ пройдена.")
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download_and_extract()
    if a.inspect:
        _inspect()
    if a.self_test or not (a.download or a.inspect):
        _self_test()
