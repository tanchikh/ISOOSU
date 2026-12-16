"""
Функциональное тестирование («чёрный ящик») сайта ИСООСУ через его HTTP-интерфейс.
Запуск из папки проекта:  python -m tests_rpz.black_box
Нейросеть заменена подставной моделью (--demo), поэтому проверяются входные данные, реакции сайта
и расчёты, а не качество выделения (оно оценивается отдельно на тестовой выборке).
"""
import io
import json
import sys
import time

import cv2
import numpy as np
import tifffile

from src.web import app as site
from src.web.service import models

models.set_demo(True)
client = site.app.test_client()

SRC = cv2.imread("results/examples/field_test1.jpg")          # 1600x1200, 0,5 м/пикс.
SMALL = cv2.resize(SRC, (800, 600), interpolation=cv2.INTER_AREA)   # тот же участок, 1 м/пикс.


def enc(ext, img=SMALL):
    ok, buf = cv2.imencode(ext, img)
    return buf.tobytes()


def geotiff(img, gsd):
    b = io.BytesIO()
    rgb = img[:, :, ::-1]
    tifffile.imwrite(b, rgb, extratags=[(33550, 'd', 3, (gsd, gsd, 0.0), True),
                                        (33922, 'd', 6, (0, 0, 0, 500000.0, 6000000.0, 0.0), True),
                                        (34735, 'H', 16, (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32637), True)])
    return b.getvalue()


def process(data=None, name="snimok.png", gsd="", params=None, mask=None, example=None, src="manual"):
    form = {"params": json.dumps(params or {}), "gsd": gsd, "gsd_source": src if gsd != "" else "default"}
    if data is not None:
        form["file"] = (io.BytesIO(data), name)
    if mask is not None:
        form["mask"] = (io.BytesIO(mask), "etalon.png")
    if example:
        form["example"] = example
    r = client.post("/api/process", data=form, content_type="multipart/form-data")
    if r.status_code != 200:
        return {"http": r.status_code, "error": r.get_json(silent=True) and r.get_json().get("error")}
    jid = r.get_json()["job"]
    for _ in range(600):
        d = client.get(f"/api/job/{jid}").get_json()
        if d["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    if d["status"] == "error":
        return {"http": 200, "error": d.get("error")}
    res = d["result"]
    res["job"] = jid
    return res


def short(res):
    if "error" in res:
        return f"Отказ (HTTP {res['http']}): {res['error']}"
    f = res["fields"]
    area = sum(x["area_px"] for x in f) * res["gsd"] ** 2 / 1e4
    s = (f"Обработано: участков {len(f)}, площадь {area:.2f} га, масштаб {res['gsd']:g} м/пикс. "
         f"({res['gsd_source']})")
    return s


results = []


def test(tid, purpose, data_desc, expected, res, verdict_ok, actual=None):
    results.append({"id": tid, "purpose": purpose, "data": data_desc, "expected": expected,
                    "actual": actual or short(res), "ok": bool(verdict_ok)})
    print(f"{tid:5s} {'OK ' if verdict_ok else 'FAIL'} {purpose} -> {actual or short(res)}")


# ---------------------------------------------------------------- эквивалентное разбиение
r = process(enc(".jpg"), "pole.jpg", gsd="1")
test("Ч1", "Правильные данные: JPG, масштаб задан (КЭ1, КЭ6, КЭ11, КЭ14, КЭ17)", "pole.jpg 800×600, масштаб 1",
     "Участки выделены, площадь рассчитана при 1 м/пикс.", r, "error" not in r and len(r["fields"]) > 0)
base_area = sum(x["area_px"] for x in r["fields"]) / 1e4

for tid, ext, name in (("Ч2", ".png", "pole.png"), ("Ч3", ".bmp", "pole.bmp"), ("Ч4", ".webp", "pole.webp")):
    r = process(enc(ext), name, gsd="1")
    test(tid, f"Допустимый формат {ext[1:].upper()} (КЭ1)", f"{name}, масштаб 1",
         "Обработка как у JPG", r, "error" not in r and len(r["fields"]) > 0)

r = process(geotiff(SRC, 0.5), "pole.tif")
test("Ч5", "GeoTIFF с привязкой, масштаб не задан (КЭ1, КЭ7)", "pole.tif 1600×1200, ModelPixelScale 0,5 м",
     "Масштаб 0,5 м/пикс. взят из файла", r, "error" not in r and abs(r["gsd"] - 0.5) < 1e-9 and r["gsd_source"] == "geotiff")

r = process(enc(".png"), "pole.png", gsd="")
test("Ч6", "Масштаб не задан, обычный снимок (КЭ7)", "pole.png, поле масштаба пустое",
     "Взят масштаб 1 м/пикс. с предупреждением «не подтверждён»", r,
     "error" not in r and r["gsd"] == 1.0 and r["gsd_source"] == "default" and any("неизвестен" in n for n in r["notes"]))

r = process("Это не изображение, а текст".encode("utf-8"), "zametki.txt", gsd="1")
test("Ч7", "Файл не является изображением (КЭ2)", "zametki.txt (текст)", "Сообщение «Не удалось прочитать снимок»", r,
     "error" in r and "прочитать снимок" in (r["error"] or ""))

png = enc(".png")
r = process(png[: len(png) // 3], "obrezan.png", gsd="1")
test("Ч8", "Повреждённый файл изображения (КЭ3)", "PNG, обрезанный до 1/3 длины", "Сообщение об ошибке чтения", r,
     "error" in r)

r = process(None, gsd="1")
test("Ч9", "Снимок не выбран (КЭ4)", "запрос без файла и без примера", "Отказ: «Выбери пример или загрузи снимок»", r,
     "error" in r and r["http"] == 400)

for tid, g, cls in (("Ч10", "0", "КЭ8"), ("Ч11", "-2", "КЭ8"), ("Ч12", "5000", "КЭ9"), ("Ч13", "abc", "КЭ10")):
    r = process(png, "pole.png", gsd=g)
    test(tid, f"Недопустимый масштаб ({cls})", f"масштаб «{g}»", "Отказ с сообщением о допустимом диапазоне или формате", r,
         "error" in r and r["http"] == 400)

r = process(png, "pole.png", gsd="1", params={"min_area": -500})
test("Ч14", "Отрицательная минимальная площадь (КЭ12)", "min_area = −500 м²", "Значение приведено к 0, обработка выполнена", r,
     "error" not in r and r["params"]["min_area"] == 0)

r = process(png, "pole.png", gsd="1", params={"min_area": "много"})
test("Ч15", "Минимальная площадь не число (КЭ13)", "min_area = «много»", "Понятное сообщение о некорректном параметре", r,
     "error" in r and "параметр" in (r["error"] or "").lower() and "could not" not in (r["error"] or ""))

r = process(png, "pole.png", gsd="1", params={"thr_extent": 3})
test("Ч16", "Порог «поле» вне диапазона (КЭ16)", "thr_extent = 3", "Порог приведён к 0,95", r,
     "error" not in r and abs(r["thresholds"]["extent"] - 0.95) < 1e-9)

r = process(png, "pole.png", gsd="1", params={"model": "resnet999"})
test("Ч17", "Несуществующая модель (КЭ18)", "model = resnet999", "Выбрана модель по умолчанию (FB-UNet)", r,
     "error" not in r and r["model"]["key"] == "fbunet2")

gt = np.zeros(SMALL.shape[:2], np.uint16)
r0 = process(png, "pole.png", gsd="1")
r = process(png, "pole.png", gsd="1", mask=cv2.imencode(".png", cv2.resize(gt, (400, 300), interpolation=cv2.INTER_NEAREST))[1].tobytes())
test("Ч18", "Эталон другого размера (КЭ21)", "эталон 400×300 при снимке 800×600", "Эталон масштабирован, метрики рассчитаны", r,
     "error" not in r and r["metrics"] is not None)

r = process(png, "pole.png", gsd="1", mask=b"not a mask")
test("Ч19", "Эталон не является изображением (КЭ22)", "файл эталона — текст", "Обработка выполнена, метрики не считаются, выдано примечание", r,
     "error" not in r and r["metrics"] is None and any("Эталон" in n for n in r["notes"]))

gt_same = np.zeros(SMALL.shape[:2], np.uint16); gt_same[50:250, 50:350] = 1; gt_same[300:550, 400:750] = 2
r = process(png, "pole.png", gsd="1", mask=cv2.imencode(".png", gt_same)[1].tobytes())
test("Ч21", "Эталон того же размера (КЭ20)", "эталон 800×600, два поля", "Метрики рассчитаны без масштабирования эталона", r,
     "error" not in r and r["metrics"] is not None,
     actual=None if "error" in r else f"Метрики рассчитаны: IoU {r['metrics'].get('iou', float('nan')):.3f}, эталонных полей {r['metrics'].get('n_gt', '–')}")

# недоступная модель: в обычном режиме без PyTorch
models.set_demo(False)
r = process(png, "pole.png", gsd="1", params={"model": "fbunet2"})
test("Ч20", "Модель недоступна (КЭ19)", "model = fbunet2, PyTorch не установлен", "Сообщение о недоступности модели с причиной", r,
     "error" in r and "недоступна" in (r["error"] or ""))
models.set_demo(True)

# ---------------------------------------------------------------- граничные значения
for tid, g, ok_expected in (("Г1", "0.0009", False), ("Г2", "0.001", True), ("Г3", "1000", True), ("Г4", "1000.1", False)):
    r = process(enc(".png", cv2.resize(SMALL, (200, 150))), "pole.png", gsd=g)
    good = ("error" not in r) == ok_expected
    test(tid, f"Граница масштаба {g}", f"масштаб {g} м/пикс.", "Принят" if ok_expected else "Отклонён", r, good)

for tid, thr, exp in (("Г5", 0.04, 0.05), ("Г6", 0.05, 0.05), ("Г7", 0.95, 0.95), ("Г8", 0.96, 0.95)):
    r = process(png, "pole.png", gsd="1", params={"thr_boundary": thr})
    test(tid, f"Граница порога «межа» {thr}", f"thr_boundary = {thr}", f"Применён порог {exp}", r,
         "error" not in r and abs(r["thresholds"]["boundary"] - exp) < 1e-9,
         actual=None if "error" in r else f"Применён порог {r['thresholds']['boundary']:g}")

# минимальная площадь точно на площади участка: фильтр «меньше минимума» не должен отбрасывать равный
r = process(png, "pole.png", gsd="1")
areas = sorted(x["area_px"] for x in r["fields"])
a_min = areas[0]
jid = r["job"]
def refine(**p):
    return client.post("/api/refine", json={"job": jid, "gsd": 1.0, "params": p}).get_json()
k_eq = len(refine(min_area=a_min)["fields"])
k_above = len(refine(min_area=a_min + 1)["fields"])
test("Г9", "Мин. площадь равна площади наименьшего участка", f"min_area = {a_min:g} м²",
     "Участок остаётся (отбрасываются только меньшие)", r, k_eq == len(areas),
     actual=f"Участков {k_eq} из {len(areas)}")
test("Г10", "Мин. площадь на 1 м² больше наименьшего участка", f"min_area = {a_min + 1:g} м²",
     "Наименьший участок отброшен", r, k_above == len(areas) - 1, actual=f"Участков {k_above} из {len(areas)}")

# объём файла: граница 400 МБ
big = b"\0" * (400 * 1024 * 1024 + 1)
r = process(big, "ogromny.png", gsd="1")
test("Г11", "Файл больше 400 МБ", "400 МБ + 1 байт", "Отказ с сообщением о превышении объёма на русском языке", r,
     "error" in r and r["http"] == 413 and "400 МБ" in (r["error"] or ""), actual=f"Отказ (HTTP {r.get('http')}): {r.get('error')}")
del big

# время пересчёта фильтров (требование 4.1.3.2 б) - не более 2 с
t0 = time.time()
for v in (0, 500, 2000, 5000):
    refine(min_area=v)
dt = (time.time() - t0) / 4
test("Г12", "Время пересчёта фильтров", "4 изменения мин. площади", "Не более 2 с на пересчёт", r, dt < 2,
     actual=f"Среднее время {dt * 1000:.0f} мс")

json.dump(results, open(sys.argv[1] if len(sys.argv) > 1 else "tests_rpz/black_box_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nВсего {len(results)}, пройдено {sum(x['ok'] for x in results)}")
