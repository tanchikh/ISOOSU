"""
Вспомогательные функции: чтение/запись изображений (в том числе GeoTIFF
и путей с кириллицей), нарезка на фрагменты.
"""
import io
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2 ** 40))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# Обычные изображения (JPG, PNG, WEBP, AVIF...)
# ---------------------------------------------------------------------------
def decode_image(data, flags=cv2.IMREAD_COLOR):
    """Байты файла -> изображение BGR (или серое при flags=0).
    Сначала OpenCV; если он не знает формат (AVIF, часть WEBP) - Pillow."""
    data = np.asarray(data, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is not None:
        return img
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data.tobytes())) as im:
            if flags in (0, cv2.IMREAD_GRAYSCALE):
                return np.array(im.convert("L"))
            return np.array(im.convert("RGB"))[:, :, ::-1].copy()
    except Exception:
        return None


def imread(path, flags=cv2.IMREAD_COLOR):
    """Читает изображение по любому пути (в том числе с кириллицей). Цвета BGR."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = decode_image(data, flags)
    if img is None:
        raise IOError(f"Не удалось прочитать файл: {path}. "
                      "Сохрани снимок как JPG или PNG.")
    return img


def imwrite(path, img, params=None):
    """Сохраняет изображение по любому пути (в том числе с кириллицей)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if not ok:
        raise IOError(f"Не удалось сохранить файл: {path}")
    buf.tofile(str(path))


# ---------------------------------------------------------------------------
# GeoTIFF (многоканальные снимки и разметка AI4Boundaries)
# ---------------------------------------------------------------------------
def read_tiff(path):
    """Читает TIFF/GeoTIFF и возвращает массив (высота, ширина, каналы).

    Пробует по очереди rasterio (лучше всего знает GeoTIFF), tifffile и Pillow,
    потому что на разных компьютерах установлено разное.
    """
    path = str(path)
    errors = []
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read()                    # (каналы, H, W)
        return np.moveaxis(arr, 0, -1)
    except Exception as e:                      # нет библиотеки или не тот формат
        errors.append(f"rasterio: {e}")
    try:
        import tifffile
        arr = tifffile.imread(path)
        return _to_hwc(arr)
    except Exception as e:
        errors.append(f"tifffile: {e}")
    try:
        from PIL import Image
        with Image.open(path) as im:
            frames = []
            for i in range(getattr(im, "n_frames", 1)):
                im.seek(i)
                frames.append(np.array(im))
        arr = frames[0] if len(frames) == 1 else np.stack(frames, axis=0)
        return _to_hwc(arr)
    except Exception as e:
        errors.append(f"Pillow: {e}")
    raise IOError(f"Не удалось прочитать TIFF {path}: " + " | ".join(errors))


def _to_hwc(arr):
    """Приводит массив к виду (H, W, C): TIFF бывает записан и как (C, H, W)."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[:, :, None]
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        return np.moveaxis(arr, 0, -1)
    return arr


def to_uint8_rgb(arr):
    """Снимок любого типа (uint8, uint16, float) -> uint8 RGB (H, W, 3).
    Для 16-битных снимков растягиваем по 1-му и 99-му перцентилю."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = arr[:, :, :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return (a * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Нарезка на фрагменты
# ---------------------------------------------------------------------------
def tile_positions(length, tile, stride=None):
    """Координаты начала фрагментов вдоль одной стороны.
    Последний фрагмент прижимается к краю, чтобы не терять край снимка."""
    stride = stride or tile
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos
