"""
Обучение одного варианта модели.

    python -m src.train --variant fbunet                 # итоговая модель
    python -m src.train --variant unet                   # базовая для сравнения
    python -m src.train --variant fbunet --smoke         # проверка за 1-2 минуты
    python -m src.train --variant fbunet --epochs 30 --batch 16

Сохраняет:
    models/<вариант>.pt                    - лучшая модель
    results/history_<вариант>.json         - метрики по эпохам
    results/curves_<вариант>.png           - графики обучения

Лучшей считается эпоха с максимальным (IoU + Boundary F1) / 2 на проверочной
выборке: важны и площадь поля, и чёткость его границ.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .ai4b import detect_layout, find_samples
from .dataset import AI4BDataset
from .fbnet import build_model, count_parameters
from .losses import FieldLoss
from .metrics import MetricAccumulator
from .postprocess import parcels_from_probs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_scaler(device):
    if device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda")          # PyTorch 2.3+
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=device.type == "cuda")


@torch.no_grad()
def validate(model, loader, loss_fn, device, t_extent=0.5, t_boundary=0.5):
    """Потери и все метрики на проверочной выборке (по отдельным полям)."""
    model.eval()
    acc = MetricAccumulator()
    losses = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast(device):
            out = model(x)
        loss, _ = loss_fn(out, batch["extent"].to(device), batch["boundary"].to(device))
        losses.append(float(loss))
        pe = torch.sigmoid(out["extent"].float())[:, 0].cpu().numpy()
        pb = torch.sigmoid(out["boundary"].float())[:, 0].cpu().numpy() if "boundary" in out else None
        gt = batch["parcels"].numpy()
        for i in range(len(pe)):
            pred = parcels_from_probs(pe[i], None if pb is None else pb[i], t_extent, t_boundary)
            acc.update(pred, gt[i])
    res = acc.result(gsd=config.AI4B_GSD)
    res["loss"] = float(np.mean(losses)) if losses else float("nan")
    res["score"] = (res["iou"] + res["bf1"]) / 2
    return res


def plot_history(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="обучение")
    ax[0].plot(ep, [h["val"]["loss"] for h in history], "o-", label="проверка")
    ax[0].set_title("Функция потерь")
    for key, name in (("iou", "IoU"), ("dice", "Dice"), ("bf1", "Boundary F1")):
        ax[1].plot(ep, [h["val"][key] for h in history], "o-", label=name)
    ax[1].set_title("Качество на проверке")
    ax[2].plot(ep, [h["val"]["hd95_m"] for h in history], "o-", label="HD95")
    ax[2].plot(ep, [h["val"]["hd_m"] for h in history], "o-", label="Hausdorff")
    ax[2].set_title("Расстояние до эталонной границы, м")
    for a in ax:
        a.set_xlabel("эпоха")
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Обучение FB-UNet и вариантов для сравнения")
    ap.add_argument("--variant", default=config.DEFAULT_VARIANT, choices=list(config.VARIANTS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop", type=int, default=config.CROP_SIZE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-tiles", type=int, default=300,
                    help="сколько проверочных фрагментов оценивать каждую эпоху")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="быстрая проверка, что всё работает")
    args = ap.parse_args()

    set_seed(config.SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Устройство: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print("Устройство: процессор (обучение будет очень медленным)")

    samples = find_samples()
    if not samples:
        raise SystemExit(f"Нет данных в {config.AI4B_DIR}. Сначала: python -m src.ai4b --download")
    layout = detect_layout(samples)
    print(f"Образцов: {len(samples)}; слой нумерации полей: {layout['enum']} (голоса {layout['votes']})")

    train_s = [s for s in samples if s["split"] == "train"]
    val_s = [s for s in samples if s["split"] == "val"]
    random.Random(config.SEED).shuffle(val_s)
    val_s = val_s[: args.val_tiles]
    if args.limit_train:
        train_s = train_s[: args.limit_train]
    if args.smoke:
        train_s, val_s = train_s[:24], val_s[:8]
        args.epochs, args.batch, args.workers = 2, 4, 0
    print(f"Обучение: {len(train_s)} фрагментов, проверка: {len(val_s)}")

    cuda = device.type == "cuda"
    dl_train = DataLoader(AI4BDataset(train_s, True, layout["enum"], args.crop),
                          batch_size=args.batch, shuffle=True, drop_last=True,
                          num_workers=args.workers, pin_memory=cuda,
                          persistent_workers=args.workers > 0)
    dl_val = DataLoader(AI4BDataset(val_s, False, layout["enum"]),
                        batch_size=max(1, args.batch // 2), shuffle=False,
                        num_workers=args.workers, pin_memory=cuda)

    flags = config.VARIANTS[args.variant]
    model = build_model(args.variant, pretrained=True).to(device)
    n_params = count_parameters(model)
    print(f"Модель: {flags['title']} | параметров {n_params:,}")

    loss_fn = FieldLoss(flags["boundary_head"], flags["consistency"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl_train)
    # скорость обучения: разгон первые 15% шагов, затем плавное снижение
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps + 1, pct_start=0.15)
    scaler = make_scaler(device)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.MODELS_DIR / f"{args.variant}.pt"
    best, history, t_start = -1.0, [], time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), []
        for step, batch in enumerate(dl_train, 1):
            x = batch["image"].to(device, non_blocking=True)
            ext = batch["extent"].to(device, non_blocking=True)
            bnd = batch["boundary"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                out = model(x)
            loss, parts = loss_fn(out, ext, bnd)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            scheduler.step()
            if not math.isfinite(parts["total"]):
                raise SystemExit("Функция потерь стала NaN/inf - обучение остановлено")
            run.append(parts["total"])
            if step % 50 == 0 or step == len(dl_train):
                print(f"\r  эпоха {epoch}/{args.epochs} шаг {step}/{len(dl_train)} "
                      f"потери {np.mean(run):.4f} | {time.time() - t0:.0f} с", end="", flush=True)
        print()

        val = validate(model, dl_val, loss_fn, device)
        elapsed = time.time() - t_start
        eta = elapsed / epoch * (args.epochs - epoch)
        print(f"  проверка: IoU {val['iou']:.4f} | Dice {val['dice']:.4f} | "
              f"BF1 {val['bf1']:.4f} | HD95 {val['hd95_m']:.1f} м | "
              f"PA {val['pixel_accuracy']:.4f} | mPA {val['mean_pixel_accuracy']:.4f} | "
              f"осталось ~{eta / 60:.0f} мин")
        history.append({"epoch": epoch, "train_loss": float(np.mean(run)), "val": val,
                        "lr": optimizer.param_groups[0]["lr"], "time_s": round(elapsed)})

        if val["score"] > best:
            best = val["score"]
            torch.save({
                "model": model.state_dict(), "variant": args.variant, "flags": flags,
                "epoch": epoch, "val": val, "enum_band": layout["enum"],
                "work_gsd": config.WORK_GSD, "params": n_params,
                "thresholds": {"extent": 0.5, "boundary": 0.5},
            }, ckpt_path)
            print(f"  сохранена лучшая модель: (IoU+BF1)/2 = {best:.4f}")

        with open(config.RESULTS_DIR / f"history_{args.variant}.json", "w", encoding="utf-8") as f:
            json.dump({"variant": args.variant, "title": flags["title"], "params": n_params,
                       "args": vars(args), "history": history}, f, ensure_ascii=False, indent=2)

    plot_history(history, config.RESULTS_DIR / f"curves_{args.variant}.png", flags["title"])
    print(f"\nГотово за {(time.time() - t_start) / 60:.1f} мин. Модель: {ckpt_path}")


if __name__ == "__main__":
    main()
