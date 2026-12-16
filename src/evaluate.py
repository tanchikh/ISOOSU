"""
Оценка всех обученных вариантов на тестовой выборке и сравнение.

    python -m src.evaluate                  # все модели из папки models (и models/runs)
    python -m src.evaluate --smoke          # быстрая проверка

Для каждого варианта и каждого его запуска (seed) из models/runs:
  1. на части проверочной выборки подбираются пороги (поле / межа);
  2. на всей тестовой выборке считаются все метрики;
  3. по запускам считаются среднее и разброс (стандартное отклонение);
  4. на сайт (models/<вариант>.pt) копируется запуск, лучший НА ПРОВЕРОЧНОЙ выборке.
Если запусков в models/runs нет, оценивается models/<вариант>.pt как один запуск.
Затем сохраняются:
  results/ablation.json, results/ablation.csv - таблица сравнения;
  results/comparison.png                       - снимок / эталон / базовая и итоговая модель;
  results/comparison_all.png                   - то же для всех шагов абляции;
  results/boundary_maps.png                    - карты межей по шагам абляции;
  results/ablation_chart.png                   - график метрик по шагам (для работы);
  results/ablation_steps.csv                   - прирост каждого шага;
  results/examples/                            - примеры с эталоном для сайта.
Тестовая выборка не участвовала ни в обучении, ни в выборе эпохи, ни в подборе порогов.
"""
import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict

import cv2
import numpy as np
import torch

from . import config
from .ai4b import detect_layout, find_samples, load_sample
from .dataset import to_tensor
from .fbnet import build_model
from .metrics import METRIC_NAMES, MetricAccumulator
from .postprocess import draw_parcels, parcels_from_probs
from .utils import imwrite


def load(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["variant"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def probabilities(model, samples, enum_band, device, batch=8):
    """Вероятности поля и межи для списка фрагментов (+ эталон, время)."""
    out_e, out_b, gts, ids = [], [], [], []
    t_net = 0.0
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        data = [load_sample(s, enum_band) for s in chunk]
        x = torch.stack([to_tensor(img) for img, _ in data]).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            out = model(x)
        pe = torch.sigmoid(out["extent"].float())[:, 0].cpu().numpy().astype(np.float16)
        pb = (torch.sigmoid(out["boundary"].float())[:, 0].cpu().numpy().astype(np.float16)
              if "boundary" in out else [None] * len(chunk))
        t_net += time.time() - t0
        out_e.extend(pe)
        out_b.extend(pb)
        gts.extend(p for _, p in data)
        ids.extend(s["id"] for s in chunk)
    return out_e, out_b, gts, ids, t_net / max(1, len(samples))


def score(pe, pb, gts, t_ext, t_bnd, ids=None):
    acc = MetricAccumulator()
    by_country = defaultdict(MetricAccumulator)
    for k in range(len(pe)):
        pred = parcels_from_probs(pe[k].astype(np.float32),
                                  None if pb[k] is None else pb[k].astype(np.float32),
                                  t_ext, t_bnd)
        acc.update(pred, gts[k])
        if ids is not None:
            by_country[ids[k].split("_")[0]].update(pred, gts[k])
    res = acc.result(gsd=config.AI4B_GSD)
    res["score"] = (res["iou"] + res["bf1"]) / 2
    if ids is not None:
        res["by_country"] = {c: {k: v for k, v in a.result(gsd=config.AI4B_GSD).items()
                                 if k in ("iou", "bf1", "hd95_m", "images")}
                             for c, a in sorted(by_country.items())}
    return res


def tune(pe, pb, gts):
    """Перебор порогов на проверочной выборке: какой даёт лучший (IoU+BF1)/2.
    Возвращает пороги и сам этот показатель (по нему выбирается лучший запуск)."""
    has_b = pb[0] is not None
    grid_e = (0.4, 0.5, 0.6)
    grid_b = (0.3, 0.4, 0.5, 0.6) if has_b else (0.5,)
    best = None
    for te in grid_e:
        for tb in grid_b:
            s = score(pe, pb, gts, te, tb)["score"]
            if best is None or s > best[0]:
                best = (s, te, tb)
    return {"extent": best[1], "boundary": best[2]}, best[0]


def pick_examples(samples, enum_band, n):
    """Тестовые фрагменты с несколькими полями, по возможности из разных стран."""
    rng = random.Random(config.SEED)
    pool = samples[:]
    rng.shuffle(pool)
    by_c, chosen = defaultdict(list), []
    for s in pool[: n * 15]:
        _, parcels = load_sample(s, enum_band)
        if 3 <= parcels.max() <= 60 and 0.3 < (parcels > 0).mean() < 0.95:
            by_c[s["country"]].append(s)
    while len(chosen) < n and any(by_c.values()):
        for c in sorted(by_c):
            if by_c[c] and len(chosen) < n:
                chosen.append(by_c[c].pop())
    # если «удобных» фрагментов мало - добираем любыми, где есть хотя бы одно поле
    for s in pool:
        if len(chosen) >= n:
            break
        if s not in chosen and load_sample(s, enum_band)[1].max() >= 1:
            chosen.append(s)
    return chosen


def export_examples(examples, enum_band):
    config.EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    listing = []
    for s in examples:
        img, parcels = load_sample(s, enum_band)
        imwrite(config.EXAMPLES_DIR / f"{s['id']}.png", img[:, :, ::-1])
        # номера полей в 16-битном PNG (в 8 бит не поместились бы больше 255 полей)
        cv2.imwrite(str(config.EXAMPLES_DIR / f"{s['id']}_gt.png"), parcels.astype(np.uint16))
        listing.append({"id": s["id"], "country": s["country"], "fields": int(parcels.max()),
                        "gsd": config.AI4B_GSD})
    with open(config.EXAMPLES_DIR / "examples.json", "w", encoding="utf-8") as f:
        json.dump(listing, f, ensure_ascii=False, indent=2)


def comparison_figure(models, examples, enum_band, device, path, names=None, n_rows=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if names is None:
        names = [v for v in ("unet", config.DEFAULT_VARIANT) if v in models] or list(models)[:2]
    names = [v for v in names if v in models]
    rows = examples[:n_rows]
    if not rows or not names:
        return
    fig, axes = plt.subplots(len(rows), 2 + len(names), figsize=(3.6 * (2 + len(names)), 3.8 * len(rows)),
                             squeeze=False)
    for r, s in enumerate(rows):
        img, gt = load_sample(s, enum_band)
        panels = [(img, "снимок"), (draw_parcels(img, gt), f"эталон: {gt.max()} полей")]
        for v in names:
            model, th = models[v]
            pe, pb, _, _, _ = probabilities(model, [s], enum_band, device, batch=1)
            pred = parcels_from_probs(pe[0].astype(np.float32),
                                      None if pb[0] is None else pb[0].astype(np.float32),
                                      th["extent"], th["boundary"])
            short = config.VARIANTS[v]["title"]
            panels.append((draw_parcels(img, pred), f"{short}\n{pred.max()} полей"))
        for c, (im, title) in enumerate(panels):
            axes[r][c].imshow(im)
            axes[r][c].set_title(title, fontsize=10)
            axes[r][c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def boundary_maps_figure(models, examples, enum_band, device, path, n_rows=3):
    """Карты межей, которые рисуют модели с головой межей: как межи «проявляются»
    от модели к модели (светлее = сеть увереннее, что здесь межа)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [v for v in config.VARIANTS if v in models and config.VARIANTS[v]["boundary_head"]]
    rows = examples[:n_rows]
    if not rows or not names:
        return
    fig, axes = plt.subplots(len(rows), 2 + len(names),
                             figsize=(3.6 * (2 + len(names)), 3.6 * len(rows)), squeeze=False)
    for r, s in enumerate(rows):
        img, gt = load_sample(s, enum_band)
        axes[r][0].imshow(img)
        axes[r][0].set_title("снимок", fontsize=10)
        axes[r][1].imshow(draw_parcels(img, gt))
        axes[r][1].set_title(f"эталон: {gt.max()} полей", fontsize=10)
        for c, v in enumerate(names, start=2):
            model, _ = models[v]
            _, pb, _, _, _ = probabilities(model, [s], enum_band, device, batch=1)
            axes[r][c].imshow(pb[0].astype(np.float32), cmap="magma", vmin=0, vmax=1)
            axes[r][c].set_title(f"межи: {config.VARIANTS[v]['title']}", fontsize=9)
        for c in range(2 + len(names)):
            axes[r][c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def ablation_figure(results, path):
    """Главный график для работы: метрики по шагам абляции и прирост каждого шага."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(results) < 2:
        return
    labels = [r["title"].split(".")[0] + "\n" + r["title"].split(". ", 1)[-1].replace("FB-UNet: ", "")
              for r in results]
    iou = [r["test"]["iou"] for r in results]
    bf1 = [r["test"]["bf1"] for r in results]
    hd = [r["test"]["hd95_m"] for r in results]
    sd = lambda k: [r.get("test_std", {}).get(k) or 0 for r in results]   # разброс по запускам
    x = np.arange(len(results))
    w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    b1 = ax1.bar(x - w / 2, iou, w, yerr=sd("iou"), capsize=4, label="IoU (поле)", color="#4C78A8")
    b2 = ax1.bar(x + w / 2, bf1, w, yerr=sd("bf1"), capsize=4, label="Boundary F1 (межи)", color="#F58518")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                     ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    steps = [""] + [f"\nБ-F1 {bf1[i] - bf1[i - 1]:+.3f}" for i in range(1, len(results))]
    ax1.set_xticklabels([l + st for l, st in zip(labels, steps)], fontsize=8)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("чем выше, тем лучше")
    ax1.set_title("Качество по шагам абляции: среднее по запускам, усы - разброс "
                  "(под названием: прирост Boundary F1 к предыдущей модели)", fontsize=10)
    ax1.legend(loc="upper left", ncol=2)
    ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, hd, 0.6, yerr=sd("hd95_m"), capsize=4, color="#72B7B2")
    for xi, v in zip(x, hd):
        ax2.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(i + 1) for i in x])
    ax2.set_xlabel("номер модели")
    ax2.set_ylabel("метры, чем ниже, тем лучше")
    ax2.set_title("HD95: крупные ошибки границы", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_steps_table(results, path):
    """Прирост каждого шага к предыдущей модели: что именно дало добавленное изменение."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["шаг", "было", "стало", "прирост IoU", "прирост Boundary F1",
                    "изменение HD95, м (минус = лучше)", "разброс BF1 (было / стало)"])
        for prev, cur in zip(results, results[1:]):
            p, c = prev["test"], cur["test"]
            w.writerow([cur["title"], prev["title"], cur["title"],
                        f"{c['iou'] - p['iou']:+.4f}", f"{c['bf1'] - p['bf1']:+.4f}",
                        f"{c['hd95_m'] - p['hd95_m']:+.2f}",
                        f"{prev.get('test_std', {}).get('bf1') or 0:.4f} / {cur.get('test_std', {}).get('bf1') or 0:.4f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="сколько тестовых фрагментов")
    ap.add_argument("--val-tiles", type=int, default=150, help="фрагментов для подбора порогов")
    ap.add_argument("--examples", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.limit, a.val_tiles, a.examples = 8, 8, 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = find_samples()
    layout = detect_layout(samples)
    enum_band = layout["enum"]
    rng = random.Random(config.SEED)
    val = [s for s in samples if s["split"] == "val"]
    test = [s for s in samples if s["split"] == "test"]
    rng.shuffle(val)
    val = val[: a.val_tiles]
    if a.limit:
        test = test[: a.limit]
    print(f"Тест: {len(test)} фрагментов, подбор порогов: {len(val)}")

    results, models = [], {}
    for variant in config.VARIANTS:
        # ровно «<вариант>_s<число>.pt»: иначе unet_bnd_s* захватил бы и файлы unet_bnd_sb_s*
        pat = re.compile(rf"{re.escape(variant)}_s\d+\.pt")
        runs = sorted(p for p in config.RUNS_DIR.glob("*.pt") if pat.fullmatch(p.name)) \
            if config.RUNS_DIR.exists() else []
        if not runs and (config.MODELS_DIR / f"{variant}.pt").exists():
            runs = [config.MODELS_DIR / f"{variant}.pt"]           # старый формат: один запуск
        if not runs:
            continue
        print(f"\n== {variant}: {config.VARIANTS[variant]['title']} | запусков: {len(runs)} ==")
        per_run, best = [], None
        for path in runs:
            model, ckpt = load(path, device)
            seed = ckpt.get("seed", config.SEED)
            pe, pb, gts, _, _ = probabilities(model, val, enum_band, device)
            th, val_score = tune(pe, pb, gts)
            ckpt["thresholds"] = th
            torch.save(ckpt, path)                       # пороги сохраняются в модель
            pe, pb, gts, ids, t_tile = probabilities(model, test, enum_band, device)
            res = score(pe, pb, gts, th["extent"], th["boundary"], ids)
            del pe, pb, gts
            print(f"  seed {seed}: пороги {th['extent']}/{th['boundary']}, проверка {val_score:.4f} | " +
                  " | ".join(f"{METRIC_NAMES.get(k, k)} {res[k]:.4f}"
                             for k in ("iou", "dice", "bf1", "hd95_m")))
            run = {"seed": seed, "file": path.name, "val_score": round(val_score, 5), "epoch": ckpt.get("epoch"),
                   "thresholds": th, "ms_per_tile": round(t_tile * 1000, 1), "test": res}
            per_run.append(run)
            if best is None or val_score > best[0]:
                best = (val_score, run, model, ckpt, path)
            else:
                del model
        _, sel, model, ckpt, sel_path = best
        if sel_path.parent != config.MODELS_DIR:
            torch.save(ckpt, config.MODELS_DIR / f"{variant}.pt")   # на сайт - лучший по проверке
        keys = [k for k, v in per_run[0]["test"].items() if isinstance(v, (int, float))]
        mean = {k: float(np.mean([r["test"][k] for r in per_run])) for k in keys}
        std = {k: (float(np.std([r["test"][k] for r in per_run], ddof=1)) if len(per_run) > 1 else None)
               for k in keys}
        mean["by_country"] = sel["test"].get("by_country")
        if len(per_run) > 1:
            print("  среднее ± разброс: " + " | ".join(f"{METRIC_NAMES.get(k, k)} {mean[k]:.4f} ± {std[k]:.4f}"
                                                      for k in ("iou", "bf1", "hd95_m")))
        print(f"  на сайт: seed {sel['seed']} (лучший на проверочной выборке)")
        results.append({
            "variant": variant, "title": config.VARIANTS[variant]["title"],
            "params": ckpt.get("params"), "epoch": sel["epoch"], "thresholds": sel["thresholds"],
            "ms_per_tile": round(float(np.mean([r["ms_per_tile"] for r in per_run])), 1),
            "n_runs": len(per_run), "selected_seed": sel["seed"],
            "test": mean, "test_std": std, "test_selected": {k: sel["test"][k] for k in keys},
            "runs": [{k: v for k, v in r.items() if k != "test"} |
                     {"test": {k: r["test"][k] for k in keys}} for r in per_run],
        })
        models[variant] = (model, sel["thresholds"])

    if not results:
        raise SystemExit(f"В {config.MODELS_DIR} нет обученных моделей")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "ablation.json", "w", encoding="utf-8") as f:
        json.dump({"tested_tiles": len(test), "bf_tolerance_px": config.BF_TOLERANCE,
                   "gsd": config.AI4B_GSD, "variants": results}, f, ensure_ascii=False, indent=2)
    keys = ("iou", "miou", "pixel_accuracy", "mean_pixel_accuracy", "dice",
            "bf1", "bf_precision", "bf_recall", "hd_m", "hd95_m")
    fmt = lambda r, k: (f"{r['test'][k]:.4f}" if not r["test_std"].get(k) else
                        f"{r['test'][k]:.4f} ± {r['test_std'][k]:.4f}")
    with open(config.RESULTS_DIR / "ablation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["модель", "параметров", "запусков"] + [METRIC_NAMES[k] for k in keys])
        for r in results:
            w.writerow([r["title"], r["params"], r["n_runs"]] + [fmt(r, k) for k in keys])
    with open(config.RESULTS_DIR / "ablation_runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")                 # каждый запуск отдельно
        w.writerow(["модель", "seed", "проверка (IoU+BF1)/2", "на сайте"] + [METRIC_NAMES[k] for k in keys])
        for r in results:
            for run in r["runs"]:
                w.writerow([r["title"], run["seed"], f"{run['val_score']:.4f}",
                            "да" if run["seed"] == r["selected_seed"] else ""] +
                           [f"{run['test'][k]:.4f}" for k in keys])

    print("\nПримеры для сайта...")
    examples = pick_examples(test, enum_band, a.examples)
    export_examples(examples, enum_band)
    comparison_figure(models, examples, enum_band, device, config.RESULTS_DIR / "comparison.png")
    comparison_figure(models, examples, enum_band, device, config.RESULTS_DIR / "comparison_all.png",
                      names=list(config.VARIANTS), n_rows=3)
    boundary_maps_figure(models, examples, enum_band, device, config.RESULTS_DIR / "boundary_maps.png")
    ablation_figure(results, config.RESULTS_DIR / "ablation_chart.png")
    write_steps_table(results, config.RESULTS_DIR / "ablation_steps.csv")
    print(f"Готово: {config.RESULTS_DIR / 'ablation.json'}, примеров {len(examples)}")


if __name__ == "__main__":
    main()
