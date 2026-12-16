"""
Чтение снимков: JPG, PNG, BMP, WEBP и GeoTIFF (в том числе 16-битный и с несколькими каналами).
Для GeoTIFF из служебных тегов берётся масштаб (метров на пиксель) и привязка к координатам.
"""
import io
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

# коды GeoTIFF-тегов
TAG_PIXEL_SCALE = 33550
TAG_TIEPOINT = 33922
TAG_GEOKEYS = 34735

LINEAR_UNITS = {9001: 1.0, 9002: 0.3048, 9003: 0.30480061}   # метр, фут, американский фут


def read_image(data, filename=""):
    """Возвращает (изображение BGR uint8, словарь с геоданными или None)."""
    name = (filename or "").lower()
    if name.endswith((".tif", ".tiff")):
        try:
            return _read_tiff(data)
        except Exception:
            pass                                    # обычный TIFF без геоданных прочитает PIL
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        hint = (" Формат AVIF читается библиотекой Pillow версии 11.3 и новее: обнови её командой "
                "«pip install -U pillow» или сохрани снимок как JPG/PNG." if name.endswith(".avif") else
                " Поддерживаются JPG, PNG, TIFF/GeoTIFF, WebP, AVIF и BMP.")
        raise ValueError(f"Не удалось прочитать снимок «{filename}».{hint}") from e
    return np.asarray(im)[:, :, ::-1].copy(), None


def _to_uint8(a):
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, (2, 98))
    if hi <= lo:
        hi = lo + 1
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _read_tiff(data):
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        tags = {t.code: t.value for t in page.tags.values()}
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=2)
    elif arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
        arr = np.transpose(arr, (1, 2, 0))          # (каналы, H, W) -> (H, W, каналы)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 2:
        arr = np.concatenate([arr[:, :, :1]] * 3, axis=2)
    arr = _to_uint8(arr[:, :, :3])
    return arr[:, :, ::-1].copy(), _geo_info(tags, arr.shape[0], arr.shape[1])


def _geo_info(tags, h, w):
    scale = tags.get(TAG_PIXEL_SCALE)
    tie = tags.get(TAG_TIEPOINT)
    if not scale or not tie or len(tie) < 6:
        return None
    sx, sy = float(scale[0]), float(scale[1])
    x0 = float(tie[3]) - float(tie[0]) * sx
    y0 = float(tie[4]) + float(tie[1]) * sy
    epsg, geographic, unit = None, False, 1.0
    keys = tags.get(TAG_GEOKEYS)
    if keys is not None and len(keys) >= 4:
        keys = list(keys)
        for i in range(int(keys[3])):
            k, loc, cnt, val = keys[4 + 4 * i: 8 + 4 * i]
            if k == 3072 and loc == 0:
                epsg = int(val)
            elif k == 2048 and loc == 0:
                epsg, geographic = int(val), True
            elif k == 3076 and loc == 0:
                unit = LINEAR_UNITS.get(int(val), 1.0)
    if geographic:
        lat = y0 - sy * h / 2
        gsd = (sx * 111320 * math.cos(math.radians(lat)) + sy * 110540) / 2
    else:
        gsd = (sx + sy) / 2 * unit
    if not (0 < gsd < 1000):
        return None
    return {"gsd": gsd, "epsg": epsg, "origin": (x0, y0), "pixel_size": (sx, sy),
            "geographic": geographic}
