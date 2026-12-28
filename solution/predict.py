"""Инференс age / mood: только numpy, OpenCV и onnxruntime (никакого PyTorch в образе)."""
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COLUMN = {"age": "age_group", "mood": "mood"}


def preprocess(bgr, size):
    """BGR uint8 любого размера -> float32 CHW. Одна и та же функция в обучении и в образе."""
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    x = cv2.resize(bgr, (size, size), interpolation=interp)
    x = x[..., ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def imread(path):
    """cv2.imread не открывает пути с кириллицей на Windows; читаем байты сами."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


def load_config(task, models_dir=MODELS):
    with open(os.path.join(models_dir, task + ".json"), encoding="utf-8") as f:
        return json.load(f)


def make_session(task, models_dir=MODELS):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # на проверке 1 ядро
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(os.path.join(models_dir, task + ".onnx"), so, providers=["CPUExecutionProvider"])


def logits_for(sess, imgs, size, batch=32, tta=False):
    """tta: усреднение логитов по снимку и его зеркальному отражению."""
    out = []
    name = sess.get_inputs()[0].name
    for i in range(0, len(imgs), batch):
        x = np.stack([preprocess(im, size) for im in imgs[i:i + batch]]).astype(np.float32)
        lg = sess.run(None, {name: x})[0]
        if tta:
            lg = (lg + sess.run(None, {name: np.ascontiguousarray(x[..., ::-1])})[0]) / 2
        out.append(lg)
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def run(task, inp, out, models_dir=MODELS):
    cfg = load_config(task, models_dir)
    classes, size = cfg["classes"], int(cfg["size"])
    bias = np.array(cfg.get("bias", [0.0] * len(classes)), np.float32)
    sess = make_session(task, models_dir)
    files = sorted(glob.glob(os.path.join(inp, "img", "*.jpg")))
    ids, imgs = [], []
    for p in files:
        im = imread(p)
        if im is None:                                   # битый файл: строка всё равно должна быть
            im = np.full((64, 64, 3), 127, np.uint8)
        ids.append(os.path.splitext(os.path.basename(p))[0])
        imgs.append(im)
    t0 = time.perf_counter()
    lg = logits_for(sess, imgs, size, tta=bool(cfg.get("tta", False))) + bias
    dt = time.perf_counter() - t0
    pred = [classes[int(k)] for k in lg.argmax(1)]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", COLUMN[task]])
        w.writerows(zip(ids, pred))
    if ids:
        print(f"[{task}] {len(ids)} снимков, {1000 * dt / len(ids):.2f} мс на лицо (предобработка + модель)", file=sys.stderr)
