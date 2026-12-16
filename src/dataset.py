"""
Загрузчик данных AI4Boundaries для PyTorch.

Обучающая выборка: случайный масштаб, кроп 384x384, повороты, отражения, цвет.
Проверочная и тестовая: фрагменты 512x512 как есть + эталонная карта полей
(она нужна для подсчёта метрик по отдельным полям).
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config
from .ai4b import augment, load_sample, make_targets

# нормализация ImageNet: её ждёт предобученный энкодер ResNet34
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(image_rgb):
    """uint8 RGB (H, W, 3) -> нормализованный тензор (3, H, W)."""
    x = (image_rgb.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def _fit(arr, size, value=0):
    """Обрезает или дополняет массив до size x size (на случай нестандартных файлов)."""
    arr = arr[:size, :size]
    h, w = arr.shape[:2]
    if h == size and w == size:
        return arr
    pad = ((0, size - h), (0, size - w)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(arr, pad, constant_values=value)


class AI4BDataset(Dataset):
    def __init__(self, samples, train, enum_band, crop=config.CROP_SIZE,
                 tile=config.TILE_SIZE):
        self.samples = list(samples)
        self.train = train
        self.enum_band = enum_band
        self.crop = crop
        self.tile = tile

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image, parcels = load_sample(self.samples[i], self.enum_band)
        image = _fit(image, self.tile)
        parcels = _fit(parcels, self.tile)
        extent, boundary = make_targets(parcels)
        item = {}
        if self.train:
            image, extent, boundary = augment(image, extent, boundary, self.crop, rng=random)
        else:
            item["parcels"] = torch.from_numpy(parcels.astype(np.int64))
        item["image"] = to_tensor(image)
        item["extent"] = torch.from_numpy(extent[None].astype(np.float32))
        item["boundary"] = torch.from_numpy(boundary[None].astype(np.float32))
        return item
