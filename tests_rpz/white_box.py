"""
Тестирование по принципу «белого ящика»: фрагмент отбора участка в pipeline.extract_fields (строки 150-165).
Решения:
  Р1: area < min_area  ИЛИ  (max_area > 0  И  area > max_area)      -> отбросить (О1)
  Р2: min_width > 0  И  width < min_width                           -> отбросить (О2)
  Р3: border  И  drop_border                                        -> отбросить (О3)
  иначе                                                             -> добавить участок (О4)
Условия: У1 area<min, У2 max>0, У3 area>max, У4 minw>0, У5 width<minw, У6 border, У7 drop_border.
Каждый тест - карта номеров с одним участком известных размеров (масштаб 1 м/пикс.).
"""
import json

import numpy as np

from src.web.service import pipeline


def run(h, w, at_border, params):
    H, W = 200, 200
    lab = np.zeros((H, W), np.int32)
    y0, x0 = (0, 0) if at_border else (50, 50)
    lab[y0:y0 + h, x0:x0 + w] = 1
    raw = {"lab": lab, "scale": 1.0, "size": (H, W), "scores": np.array([0, 0.9], np.float32)}
    f = pipeline.extract_fields(raw, 1.0, params)
    return f


def info(f):
    if not f:
        return "участок отброшен"
    x = f[0]
    return f"участок добавлен: площадь {x['area_px']:g} м², ширина {x['width_px']:g} м, край {'да' if x['border'] else 'нет'}"


P0 = {"min_area": 0, "max_area": 0, "min_width": 0, "drop_border": False}
# (номер, метод, назначение, (h, w, у края), параметры, ожидаемо добавлен?)
CASES = [
    # покрытие операторов
    ("Б1", "операторов", "О1: площадь меньше минимума", (10, 10, False), {**P0, "min_area": 500}, False),
    ("Б2", "операторов", "О2: участок уже минимальной ширины", (6, 100, False), {**P0, "min_width": 10}, False),
    ("Б3", "операторов", "О3: участок у края при исключении краевых", (30, 30, True), {**P0, "drop_border": True}, False),
    ("Б4", "операторов", "О4: участок проходит все фильтры", (40, 40, False), {**P0, "min_area": 500}, True),
    # покрытие решений (каждое решение - «да» и «нет»)
    ("Б5", "решений", "Р1 = да за счёт максимума", (40, 40, False), {**P0, "max_area": 1000}, False),
    ("Б6", "решений", "Р1 = нет, Р2 = нет (фильтр ширины выключен), Р3 = нет", (6, 100, False), P0, True),
    ("Б7", "решений", "Р3 = нет: участок у края, исключение выключено", (30, 30, True), P0, True),
    # условия и их сочетания
    ("Б8", "условий", "У2 = да, У3 = нет: площадь не больше максимума", (30, 30, False), {**P0, "max_area": 1000}, True),
    ("Б9", "условий", "У4 = да, У5 = нет: участок шире минимума", (40, 40, False), {**P0, "min_width": 10}, True),
    ("Б10", "условий", "У6 = нет, У7 = да: исключение включено, участок не у края", (30, 30, False), {**P0, "drop_border": True}, True),
    ("Б11", "комбинаторное", "У1 = да при У2 = У3 = да: короткое замыкание «ИЛИ»", (10, 10, False), {**P0, "min_area": 500, "max_area": 50}, False),
    ("Б12", "комбинаторное", "Граница У1: площадь равна минимуму (условие строгое «<»)", (20, 25, False), {**P0, "min_area": 500}, True),
    ("Б13", "комбинаторное", "Граница У3: площадь равна максимуму", (20, 25, False), {**P0, "max_area": 500}, True),
    ("Б14", "комбинаторное", "Все фильтры включены, участок проходит все три решения", (40, 40, False),
     {"min_area": 500, "max_area": 5000, "min_width": 10, "drop_border": True}, True),
]

out = []
for tid, method, purpose, (h, w, b), params, keep in CASES:
    f = run(h, w, b, params)
    ok = bool(f) == keep
    p_txt = ", ".join(f"{k}={v}" for k, v in params.items() if v not in (0, False)) or "фильтры выключены"
    out.append({"id": tid, "method": method, "purpose": purpose,
                "data": f"участок {h}×{w} м{', у края' if b else ''}; {p_txt}",
                "expected": "добавлен" if keep else "отброшен", "actual": info(f), "ok": ok})
    print(f"{tid:4s} {'OK ' if ok else 'FAIL'} {method:13s} {purpose} -> {info(f)}")

json.dump(out, open("tests_rpz/white_box_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nВсего {len(out)}, пройдено {sum(x['ok'] for x in out)}")
