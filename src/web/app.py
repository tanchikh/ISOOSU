"""
Сайт курсовой (вариант 1): поля по снимку с помощью наших моделей (FB-UNet и варианты из абляции).

Загрузка снимка -> выбор модели -> отдельные поля, площадь и периметр -> схема с цифрами ->
отчёт для сотрудников (PDF, Excel, CSV, GeoJSON). Светлая и тёмная тема.

Запуск из папки проекта:
    python -m src.web.app            ->  http://127.0.0.1:5000
    python -m src.web.app --demo     ->  проверка сайта без PyTorch и весов (результат не настоящий)
"""
import argparse
import mimetypes
import io
import json
import re
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from werkzeug.exceptions import HTTPException
from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory

from .. import config
from .service import imaging, models, pipeline, report

EXAMPLES = config.EXAMPLES_DIR
TMP = Path(tempfile.mkdtemp(prefix="field_site_"))
DEFAULT_GSD = float(config.WORK_GSD)      # масштаб, на котором училась модель (1 м/пикс.)
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
PREVIEW_SIDE = 2400
MAX_JOBS = 8

# На некоторых Windows реестр сообщает для .css/.js тип text/plain, и браузер не применяет стили и не запускает
# скрипт (страница выглядит «голой»). Задаём типы явно.
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")

app = Flask(__name__)
app.json.sort_keys = False
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

@app.errorhandler(HTTPException)
def _http_error(e):
    if request.path.startswith("/api/"):
        if e.code == 413:
            return jsonify(error="Файл слишком большой: допустимый объём снимка – не более 400 МБ."), 413
        return jsonify(error=e.description or e.name), e.code
    return e


@app.errorhandler(Exception)
def _any_error(e):
    if isinstance(e, HTTPException):
        return e
    traceback.print_exc()
    if request.path.startswith("/api/"):
        return jsonify(error=f"Внутренняя ошибка: {e}"), 500
    raise e


JOBS = OrderedDict()
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()            # модели считают по одной: так не кончается память


def _new_job():
    with JOBS_LOCK:
        jid = uuid.uuid4().hex[:12]
        JOBS[jid] = {"id": jid, "status": "queued", "progress": 0.0, "message": "В очереди...", "created": time.time()}
        while len(JOBS) > MAX_JOBS:
            old, _ = JOBS.popitem(last=False)
            (TMP / f"{old}.jpg").unlink(missing_ok=True)
        return JOBS[jid]


def _get(jid):
    job = JOBS.get(jid)
    if job is None:
        abort(404, "Задача не найдена. Загрузи снимок заново.")
    return job


def _progress(job):
    def cb(frac, msg):
        job["progress"], job["message"] = float(frac), msg
    return cb


def _run(job, data, filename, params, gsd_in, gsd_source, example_gsd=None, ref=None):
    t0 = time.time()
    try:
        job.update(status="running", message="Читаю снимок...", progress=0.01)
        bgr, geo = imaging.read_image(data, filename)
        h, w = bgr.shape[:2]
        if gsd_in is None or gsd_source == "default":
            if geo:
                gsd, source = geo["gsd"], "geotiff"
            elif example_gsd:
                gsd, source = example_gsd, "dataset"
            else:
                gsd, source = DEFAULT_GSD, "default"
        else:
            gsd, source = gsd_in, gsd_source

        k = min(1.0, PREVIEW_SIDE / max(h, w))
        prev = bgr if k == 1 else cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        prev_path = TMP / f"{job['id']}.jpg"
        cv2.imwrite(str(prev_path), prev, [cv2.IMWRITE_JPEG_QUALITY, 90])

        p = pipeline.clean_params(params)
        with RUN_LOCK:
            raw = pipeline.process(np.ascontiguousarray(bgr[:, :, ::-1]), p, gsd, _progress(job))
        job.update(message="Считаю площади и периметры...", progress=0.95)
        metrics, gt = None, None
        if ref is not None:
            try:
                metrics, gt = _reference_metrics(ref, raw, (h, w))
            except Exception as e:                               # noqa: BLE001
                traceback.print_exc()
                raw["notes"].append(f"Эталонную разметку прочитать не удалось ({e}), метрики не посчитаны.")
        fields = pipeline.extract_fields(raw, gsd, p)
        notes = list(raw["notes"])
        if source == "default":
            notes.insert(0, f"Масштаб снимка неизвестен, взято {DEFAULT_GSD:g} м/пикс. (как у снимков, на которых "
                            "училась модель). Задай реальный масштаб: от него зависят и границы, и площади.")
        m = models.get_model(p["model"])
        job.update(filename=filename, size=(h, w), params=p, model_title=f"{m.num}. {m.title}" if m.num else m.title,
                   has_boundary=bool(m.cfg.get("boundary_head")), thresholds=raw["thresholds"],
                   work_gsd=raw["work_gsd"], gsd_run=gsd, metrics=metrics, gt=gt, views={},
                   fields=fields, raw=raw, gsd=gsd, gsd_source=source, geo=geo, preview=str(prev_path),
                   notes=notes, seconds=round(time.time() - t0, 1), device=models.device_name(),
                   status="done", progress=1.0, message="Готово")
    except models.ModelError as e:
        job.update(status="error", error=str(e))
    except Exception as e:                                       # noqa: BLE001
        traceback.print_exc()
        job.update(status="error", error=f"Ошибка обработки: {e}")


VIEWS = ("lines", "boundary", "gt", "errors")


def _reference_metrics(ref, raw, size):
    """Метрики по эталону - тем же кодом, что в курсовой (src/metrics.py), в рабочем разрешении модели."""
    from ..metrics import image_metrics
    from ..predict import read_reference_mask

    gt = read_reference_mask(ref)
    h, w = size
    if gt.shape[:2] != (h, w):
        gt = cv2.resize(gt.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
    lab = raw["lab"]
    gt_w = cv2.resize(gt.astype(np.int32), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = image_metrics(lab, gt_w, gsd=raw["work_gsd"])
    p, g = lab > 0, gt_w > 0
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    m["precision"] = tp / (tp + fp) if tp + fp else float("nan")     # точность: доля найденного, что верно
    m["recall"] = tp / (tp + fn) if tp + fn else float("nan")        # полнота: доля эталона, что найдена
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else
                 (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v))
             for k, v in m.items()}
    return clean, gt


def _view_available(job, name):
    if name == "boundary":
        return job["raw"].get("pb") is not None
    if name in ("gt", "errors"):
        return job.get("gt") is not None
    return True


def _render_view(job, name):
    """Растровые виды как на прежнем сайте: межи на фото, что видит сеть, эталон, карта ошибок."""
    from ..postprocess import draw_boundary_map, draw_error_map, draw_lines

    path = TMP / f"{job['id']}_{name}.png"
    if path.exists():
        return path
    photo = cv2.imread(job["preview"])[:, :, ::-1].copy()
    ph, pw = photo.shape[:2]
    near = lambda a: cv2.resize(a.astype(np.int32), (pw, ph), interpolation=cv2.INTER_NEAREST)
    lab = near(job["raw"]["lab"])
    if name == "lines":
        out = draw_lines(photo, lab)
    elif name == "boundary":
        pb = cv2.resize(job["raw"]["pb"].astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR)
        out = draw_boundary_map(pb, photo)
    elif name == "gt":
        out = draw_lines(photo, near(job["gt"]), color=(255, 255, 255))
    else:
        out = draw_error_map(lab, near(job["gt"]), photo)
    cv2.imwrite(str(path), np.ascontiguousarray(out[:, :, ::-1]))
    return path


def _result(job):
    h, w = job["size"]
    geo = job.get("geo")
    return {
        "job": job["id"], "filename": job["filename"],
        "image": {"w": w, "h": h, "url": f"/api/image/{job['id']}"},
        "gsd": job["gsd"], "gsd_source": job["gsd_source"],
        "geo": {"epsg": geo["epsg"], "geographic": geo["geographic"]} if geo else None,
        "model": {"key": job["params"]["model"], "title": job["model_title"]},
        "gsd_run": job["gsd_run"], "work_gsd": job["work_gsd"], "thresholds": job["thresholds"],
        "metrics": job.get("metrics"), "has_gt": job.get("gt") is not None,
        "views": [v for v in VIEWS if _view_available(job, v)],
        "params": job["params"], "fields": job["fields"], "notes": job["notes"],
        "seconds": job["seconds"], "device": job["device"],
    }


# ---------------------------------------------------------------------------
# Страницы и данные
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


def _ablation_table():
    """Таблица сравнения моделей на тестовой выборке (results/ablation.json, его пишет src/evaluate.py)."""
    try:
        data = json.loads((config.RESULTS_DIR / "ablation.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    rows = []
    for v in data.get("variants", []):
        t = v.get("test", {})
        num_title = config.VARIANTS.get(v.get("variant"), {}).get("title", v.get("title", v.get("variant")))
        sd = v.get("test_std") or {}
        keys = ("iou", "dice", "pixel_accuracy", "mean_pixel_accuracy", "bf1",
                "bf_precision", "bf_recall", "hd_m", "hd95_m", "precision", "recall")
        rows.append({"variant": v.get("variant"), "title": num_title, "params": v.get("params"),
                     "ms_per_tile": v.get("ms_per_tile"), "n_runs": v.get("n_runs", 1),
                     "selected_seed": v.get("selected_seed"),
                     **{k: t.get(k) for k in keys}, "std": {k: sd.get(k) for k in keys}})
    return {"tested_tiles": data.get("tested_tiles"), "bf_tolerance_px": data.get("bf_tolerance_px", config.BF_TOLERANCE),
            "gsd": data.get("gsd", config.AI4B_GSD), "rows": rows}


@app.get("/api/models")
def api_models():
    d = dict(pipeline.DEFAULTS, model=models.default_key())
    return jsonify({"models": models.describe_models(), "device": models.device_name(),
                    "defaults": d, "default_gsd": DEFAULT_GSD, "demo": models._demo,
                    "models_dir": str(config.MODELS_DIR), "torch": models.torch_ready(),
                    "files": sum(m.path.exists() for m in models.all_models()),
                    "ablation": _ablation_table()})


def _examples():
    """Примеры из тестовой выборки (results/examples/examples.json) и любые другие картинки из этой папки."""
    out, seen = [], set()
    try:
        listing = json.loads((EXAMPLES / "examples.json").read_text(encoding="utf-8"))
    except Exception:
        listing = []
    for e in listing:
        name = f"{e.get('id')}.png"
        if (EXAMPLES / name).exists():
            n = e.get("fields")
            label = e.get("country") or Path(name).stem
            out.append({"name": name, "label": f"{label} · {n} пол." if n else label,
                        "gsd": e.get("gsd") or config.AI4B_GSD})
            seen.add(name)
    if EXAMPLES.exists():
        for p in sorted(EXAMPLES.iterdir()):
            if p.suffix.lower() in IMG_EXT and p.name not in seen and not p.stem.endswith("_gt"):
                out.append({"name": p.name, "label": p.stem[:18], "gsd": None})
    return out


@app.get("/api/examples")
def api_examples():
    return jsonify({"examples": _examples()})


@app.get("/examples/<path:name>")
def example_file(name):
    return send_from_directory(EXAMPLES, Path(name).name)


def _is_number(v):
    if isinstance(v, bool):
        return True
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


@app.post("/api/process")
def api_process():
    try:
        params = json.loads(request.form.get("params") or "{}")
        gsd = request.form.get("gsd", "").replace(",", ".").strip()
        gsd = float(gsd) if gsd else None
    except ValueError:
        return jsonify({"error": "Некорректные параметры"}), 400
    try:
        pipeline.clean_params(params)                      # проверка параметров до запуска обработки
    except (TypeError, ValueError):
        bad = next((k for k, v in params.items() if k in pipeline.DEFAULTS and k not in ("model", "order")
                    and v not in (None, "") and not _is_number(v)), "")
        return jsonify({"error": f"Некорректное значение параметра «{bad}»: ожидается число."}), 400
    if gsd is not None and not (0.001 <= gsd <= 1000):
        return jsonify({"error": "Масштаб должен быть от 0,001 до 1000 м/пикс."}), 400
    gsd_source = request.form.get("gsd_source") or "default"

    file = request.files.get("file")
    example_gsd, ref = None, None
    mask = request.files.get("mask")
    example = request.form.get("example")
    if file and file.filename:
        data, filename = file.read(), file.filename
        if mask and mask.filename:
            ref = mask.read()
    elif example:
        path = EXAMPLES / Path(example).name
        if not path.exists():
            return jsonify({"error": "Пример не найден"}), 400
        data, filename = path.read_bytes(), path.name
        example_gsd = next((e["gsd"] for e in _examples() if e["name"] == path.name), None)
        gt_path = EXAMPLES / f"{path.stem}_gt.png"
        if gt_path.exists():
            ref = gt_path.read_bytes()
    else:
        return jsonify({"error": "Выбери пример или загрузи снимок"}), 400

    job = _new_job()
    threading.Thread(target=_run, args=(job, data, filename, params, gsd, gsd_source, example_gsd, ref), daemon=True).start()
    return jsonify({"job": job["id"]})


@app.get("/api/job/<jid>")
def api_job(jid):
    job = _get(jid)
    out = {"status": job["status"], "progress": job["progress"], "message": job["message"]}
    if job["status"] == "error":
        out["error"] = job.get("error", "Неизвестная ошибка")
    if job["status"] == "done":
        out["result"] = _result(job)
    return jsonify(out)


@app.get("/api/image/<jid>")
def api_image(jid):
    job = _get(jid)
    if "preview" not in job:
        abort(404)
    return send_file(job["preview"], mimetype="image/jpeg", max_age=3600)


@app.get("/api/view/<jid>/<name>")
def api_view(jid, name):
    job = _get(jid)
    if job["status"] != "done" or name not in VIEWS or not _view_available(job, name):
        abort(404, "Такого вида нет для этого снимка.")
    return send_file(_render_view(job, name), mimetype="image/png", max_age=3600)


@app.post("/api/refine")
def api_refine():
    """Быстрый пересчёт без повторного запуска модели: фильтры, упрощение контуров, масштаб."""
    body = request.get_json(force=True, silent=True) or {}
    job = _get(body.get("job"))
    if job["status"] != "done":
        return jsonify({"error": "Снимок ещё обрабатывается"}), 409
    try:
        gsd = float(body.get("gsd") or job["gsd"])
    except ValueError:
        return jsonify({"error": "Некорректный масштаб"}), 400
    p = dict(job["params"])
    p.update({k: v for k, v in (body.get("params") or {}).items() if k not in pipeline.MODEL_KEYS})
    try:
        p = pipeline.clean_params(p)
    except (TypeError, ValueError):
        return jsonify({"error": "Некорректное значение фильтра: ожидается число."}), 400
    job["params"], job["gsd"] = p, gsd
    job["fields"] = pipeline.extract_fields(job["raw"], gsd, p)
    return jsonify({"fields": job["fields"], "params": p,
                    "rerun": abs(gsd - job["gsd_run"]) > 1e-9 * max(1.0, gsd)})


@app.post("/api/report/<fmt>")
def api_report(fmt):
    if fmt not in report.BUILDERS:
        abort(404)
    body = request.get_json(force=True, silent=True) or {}
    job = _get(body.get("job"))
    if job["status"] != "done":
        return jsonify({"error": "Снимок ещё обрабатывается"}), 409
    try:
        r = report.Report(job, body.get("state"))
        build, mime, ext = report.BUILDERS[fmt]
        data = build(r)
    except Exception as e:                                       # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": f"Не удалось собрать отчёт: {e}"}), 500
    return send_file(io.BytesIO(data), mimetype=mime, as_attachment=True, download_name=f"{r.file_stem()}.{ext}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--demo", action="store_true", help="подставная модель для проверки сайта без весов")
    a = ap.parse_args()
    if a.demo:
        models.set_demo(True)
        print("ДЕМО-РЕЖИМ: вместо нейросети работает простая подставная модель, результат не настоящий.")
    static = Path(app.static_folder)
    missing = [n for n in ("app.js", "style.css") if not (static / n).exists()]
    if missing:
        print(f"ВНИМАНИЕ: в папке {static} нет файлов {', '.join(missing)} - страница откроется без оформления. "
              "Скопируй папку src/web/static из архива целиком.")
    found = [m.key for m in models.all_models() if m.status()[0]]
    print(f"Моделей найдено: {len(found)} из {len(config.VARIANTS)} (папка {config.MODELS_DIR})")
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}"
    print(f"\nСайт: {url}   (остановить - Ctrl+C)\n")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
