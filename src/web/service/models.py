"""
Модели курсовой (вариант 1): шесть вариантов из абляционного исследования.

Файлы весов лежат в папке models/ проекта и называются по варианту: unet.pt, unet_bnd.pt, ...,
fbunet.pt (так их сохраняет обучение на Kaggle). Загрузка и сам расчёт - через src/predict.py,
то есть ровно тем же кодом, которым модели оценивались в курсовой.

Для проверки сайта без PyTorch и без весов можно запустить
    python -m src.web.app --demo
тогда вместо нейросети работает простая подставная модель (результат не настоящий).
"""
import importlib.util
import json
import threading

import numpy as np

from ... import config

SHORT = {   # короткие пояснения для карточек на сайте
    "unet": "Обычная U-Net с энкодером ResNet34, предсказывает только «поле / не поле».",
    "unet_bnd": "Добавлена вторая голова, которая отдельно ищет межи между полями.",
    "unet_bnd_sb": "Добавлен межевой блок: направленные полосовые свёртки для длинных узких меж.",
    "fbunet2": "Итоговая модель: голова межей, межевой блок и согласованность карты межей с картой полей.",
    # модели первого этапа (если в config.py вернуть шесть вариантов)
    "unet_bnd_ctx": "Добавлены блоки внимания и ASPP: модель видит больше окружения.",
    "unet_bnd_strip": "Добавлен межевой блок: направленные полосовые свёртки для длинных узких меж.",
    "unet_bnd_strip_fb": "Добавлена обратная связь: найденные межи помогают уточнить заливку полей.",
    "fbunet": "Все блоки первого этапа плюс согласованность карты межей и карты полей.",
}


class ModelError(Exception):
    pass


def torch_ready():
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "torchvision"))


def device_name():
    if not torch_ready():
        return "процессор"
    try:
        import torch
        if torch.cuda.is_available():
            return "видеокарта " + torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "процессор"


def _ablation():
    path = config.RESULTS_DIR / "ablation.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {v["variant"]: v for v in data.get("variants", [])}
    except Exception:
        return {}


def _clean_title(title):
    """«3. + внимание и ASPP» -> номер 3 и подпись."""
    num, _, rest = title.partition(".")
    return (num.strip(), rest.strip()) if num.strip().isdigit() else ("", title)


class OwnModel:
    def __init__(self, variant, demo=False):
        self.key = variant
        self.demo = demo
        self.cfg = config.VARIANTS[variant]
        self.num, self.title = _clean_title(self.cfg["title"])
        self.seg = None
        self.lock = threading.Lock()

    @property
    def path(self):
        return config.MODELS_DIR / f"{self.key}.pt"

    def status(self):
        if self.demo:
            return True, "демо-режим"
        if not self.path.exists():
            return False, f"нет файла models/{self.key}.pt"
        if not torch_ready():
            return False, "не установлен PyTorch"
        return True, "готова"

    def ensure_loaded(self, log=print):
        with self.lock:
            if self.seg is not None:
                return self.seg
            ok, note = self.status()
            if not ok:
                raise ModelError(f"Модель «{self.title}» недоступна: {note}.")
            if self.demo:
                self.seg = _DemoSegmenter()
            else:
                log("Загрузка модели...")
                from ...predict import Segmenter
                self.seg = Segmenter(self.path)
            return self.seg

    def describe(self, abl):
        ok, note = self.status()
        a = abl.get(self.key, {})
        test = a.get("test", {})
        std = a.get("test_std") or {}
        return {
            "key": self.key, "num": self.num, "title": self.title,
            "details": SHORT.get(self.key, ""),
            "final": self.key == config.DEFAULT_VARIANT,
            "boundary": bool(self.cfg.get("boundary_head")),
            "iou": test.get("iou"), "bf1": test.get("bf1"),
            "iou_std": std.get("iou"), "bf1_std": std.get("bf1"), "n_runs": a.get("n_runs", 1),
            "ms_per_tile": a.get("ms_per_tile"),
            "available": ok, "note": note,
        }


class _DemoSegmenter:
    """Подставная «модель» для проверки сайта: границы по резким перепадам цвета. Не нейросеть."""
    thresholds = {"extent": 0.5, "boundary": 0.5}
    work_gsd = config.WORK_GSD

    def infer(self, tiles):
        import cv2
        pe, pb = [], []
        for t in tiles:
            g = cv2.medianBlur(cv2.GaussianBlur(t, (9, 9), 0), 7).astype(np.float32)
            grad = sum(np.abs(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1))
                       for c in range(3))
            b = np.clip(grad / 160.0, 0, 1)
            b = cv2.dilate(b, np.ones((3, 3), np.uint8))
            pb.append(b)
            pe.append(np.full(b.shape, 0.9, np.float32))
        return np.stack(pe), np.stack(pb)


_models = {}
_demo = False


def set_demo(flag):
    global _demo
    _demo = bool(flag)
    _models.clear()


def all_models():
    for v in config.VARIANTS:
        if v not in _models:
            _models[v] = OwnModel(v, demo=_demo)
    return [_models[v] for v in config.VARIANTS]


def default_key():
    ms = all_models()
    ready = [m.key for m in ms if m.status()[0]]
    if config.DEFAULT_VARIANT in ready:
        return config.DEFAULT_VARIANT
    return ready[-1] if ready else config.DEFAULT_VARIANT


def get_model(key):
    for m in all_models():
        if m.key == key:
            return m
    raise ModelError("Неизвестная модель.")


def describe_models():
    abl = _ablation()
    return [m.describe(abl) for m in all_models()]
