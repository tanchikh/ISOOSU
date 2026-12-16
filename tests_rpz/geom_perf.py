"""Проверка расчёта площади и периметра на эталонных фигурах и времени обработки снимка 2048×2048 (демо-модель)."""
import json
import math
import time

import cv2
import numpy as np

from src.web.service import models, pipeline

models.set_demo(True)
out = {"shapes": [], "perf": {}}


def one(mask, name, area_true, perim_true, gsd=1.0):
    lab = (mask > 0).astype(np.int32)
    raw = {"lab": lab, "scale": 1.0, "size": lab.shape, "scores": np.array([0, 0.9], np.float32)}
    f = pipeline.extract_fields(raw, gsd, {"min_area": 0})[0]
    a, p = pipeline.metrics(f, gsd)
    ea, ep = (a - area_true) / area_true * 100, (p - perim_true) / perim_true * 100
    out["shapes"].append({"name": name, "area_true": area_true, "area": a, "err_area": ea,
                          "perim_true": perim_true, "perim": p, "err_perim": ep})
    print(f"{name:40s} S={a:10.0f} (ист. {area_true:10.0f}, {ea:+.2f} %)  P={p:7.1f} (ист. {perim_true:7.1f}, {ep:+.2f} %)")


N = 1200
m = np.zeros((N, N), np.uint8); m[100:200, 100:200] = 1
one(m, "Квадрат 100×100 м (1 га)", 10000, 400)
m = np.zeros((N, N), np.uint8); m[100:300, 100:600] = 1
one(m, "Прямоугольник 200×500 м (10 га)", 100000, 1400)
m = np.zeros((N, N), np.uint8); cv2.circle(m, (600, 600), 300, 1, -1)
one(m, "Круг радиусом 300 м (28,3 га)", math.pi * 300 ** 2, 2 * math.pi * 300)
m = np.zeros((N, N), np.uint8)
box = cv2.boxPoints(((600, 600), (400, 250), 30)).astype(np.int32); cv2.fillPoly(m, [box], 1)
one(m, "Прямоугольник 400×250 м, поворот 30° (10 га)", 100000, 1300)
m = np.zeros((N, N), np.uint8); m[100:150, 100:300] = 1
one(m, "Прямоугольник 50×200 м при 0,5 м/пикс. (0,25 га)", 2500, 250, gsd=0.5)

# время: снимок 2048×2048 при 1 м/пикс., демо-модель (нейросеть не участвует)
img = cv2.imread("results/examples/field_test1.jpg")[:, :, ::-1]
img = cv2.resize(img, (2048, 2048))
t0 = time.time()
raw = pipeline.process(img, {}, 1.0)
t1 = time.time()
fields = pipeline.extract_fields(raw, 1.0, {})
t2 = time.time()
out["perf"] = {"tiles": raw["tiles"], "process_s": t1 - t0, "extract_s": t2 - t1, "fields": len(fields)}
print(out["perf"])
json.dump(out, open("tests_rpz/geom_perf.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
