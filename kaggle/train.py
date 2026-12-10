"""PDC Assignment 2 - Food-101 classifier, trained on Kaggle GPU T4 x2.
Student: Muhammad Huzaifa (FA23-BCS-113)

Two modes, chosen automatically:
  * First run  - the checkpoint dataset has no model.pt yet:
                 ImageNet-pretrained ResNet-50, all of train.txt, 15-20 epochs.
                 Also times ONE epoch on 1 GPU before the real 2-GPU run (speed-up study).
  * Retrain    - the checkpoint dataset has model.pt:
                 load it, train 5 epochs on the new batch rows + 30,000 random train.txt images.
Both modes evaluate top-1 accuracy on test.txt and write model.pt + metrics.json to /kaggle/working.

Parallelism: data parallelism over all visible GPUs with torch.nn.DataParallel
(each batch is split between the 2 T4s, gradients are summed on GPU 0),
plus mixed precision (fp16 autocast) for speed.
"""
import csv, json, math, os, random, sys, time, zipfile, zlib, importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

STUDENT_ID = "FA23-BCS-113"
INPUT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
SMOKE = os.environ.get("SMOKE") == "1"          # tiny local test run on CPU

MIN_EPOCHS, MAX_EPOCHS = 15, 20                  # first run
TARGET_MINUTES = 42                              # aim for the first run's training time
MAX_MINUTES = 85                                 # stay inside the graded 30-90 minute window
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
PER_GPU_BATCH = 96
LR_FIRST = 0.03                                  # for a global batch of 192
LR_RETRAIN = 0.003
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# --------------------------------------------------------------------- finding the inputs
def walk(root):
    """Yield all files under root but never descend into Food-101's 101k-file images/ folder."""
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "images"]
        for f in files:
            yield Path(d) / f


def find_inputs():
    food, cfg, split_py, batch_name, ckpt, prev_metrics = None, None, None, "none", None, None
    csvs = {}
    for p in walk(INPUT):
        if p.name == "classes.txt" and p.parent.name == "meta" and (p.parent.parent / "images").is_dir():
            food = p.parent.parent
        elif p.name == "split.py":
            split_py = p
        elif p.name == "current_batch.txt":
            batch_name = p.read_text().strip() or "none"
        elif p.suffix == ".csv":
            csvs[p.stem] = p
        elif p.name == "model.pt":
            ckpt = p
        elif p.name == "metrics.json":
            prev_metrics = p
        elif p.suffix == ".json" and p.name not in ("dataset-metadata.json", "kernel-metadata.json"):
            try:
                if "seed" in json.loads(p.read_text()):
                    cfg = p
            except Exception:
                pass
    if food is None or cfg is None or split_py is None:
        sys.exit(f"Missing input: food={food} config={cfg} split.py={split_py}")
    batch_csv = csvs.get(batch_name) if batch_name != "none" else None
    return food, cfg, split_py, batch_name, batch_csv, ckpt, prev_metrics


def run_split(split_py, cfg_path, food):
    spec = importlib.util.spec_from_file_location("split", split_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = json.loads(Path(cfg_path).read_text())
    train, test, _ = mod.split(cfg["seed"], food, cfg["train_frac"], cfg["test_frac"])
    return train, test


# --------------------------------------------------------------------- data
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.25, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
EVAL_TF = transforms.Compose([                   # the web app uses exactly the same steps
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class FoodSet(Dataset):
    def __init__(self, food, items, tf):
        self.img_dir, self.items, self.tf = Path(food) / "images", items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        with Image.open(self.img_dir / f"{iid}.jpg") as im:
            return self.tf(im.convert("RGB")), y


def loader(food, items, tf, batch, shuffle):
    workers = 0 if SMOKE else min(8, os.cpu_count() or 2)
    return DataLoader(FoodSet(food, items, tf), batch_size=batch, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle, persistent_workers=workers > 0,
                      prefetch_factor=4 if workers else None)


# --------------------------------------------------------------------- model
class AmpModel(nn.Module):
    """Runs the forward pass in fp16; inside forward() so every DataParallel replica uses it."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            return self.net(x)


def make_net(num_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if (pretrained and not SMOKE) else None
    net = torchvision.models.resnet50(weights=w)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def wrap(net, gpus):
    dev = "cuda" if gpus else "cpu"
    m = AmpModel(net).to(dev).to(memory_format=torch.channels_last)
    if gpus > 1:
        m = nn.DataParallel(m, device_ids=list(range(gpus)))
    return m, dev


def run_epoch(model, dev, dl, opt, scaler, lr_at, step0, crit):
    model.train()
    t0, step, seen, loss_sum = time.time(), step0, 0, 0.0
    for x, y in dl:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        loss = crit(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1; seen += len(y); loss_sum += loss.item() * len(y)
        if SMOKE and step - step0 >= 3:
            break
    if dev == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0, step, loss_sum / max(seen, 1), seen


@torch.no_grad()
def evaluate(model, dev, food, items, gpus):
    model.eval()
    dl = loader(food, items, EVAL_TF, PER_GPU_BATCH * 2 * max(gpus, 1), False)
    correct = total = 0
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        pred = model(x).argmax(1).cpu()
        correct += (pred == y).sum().item(); total += len(y)
        if SMOKE and total >= 16:
            break
    return correct / max(total, 1)


def make_opt(net, lr):
    decay, no_decay = [], []
    for n, p in net.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return torch.optim.SGD([{"params": decay, "weight_decay": 1e-4},
                            {"params": no_decay, "weight_decay": 0.0}],
                           lr=lr, momentum=0.9, nesterov=True)


def cosine(lr, warm, total):
    def f(step):
        if step < warm:
            return lr * (step + 1) / warm
        p = min(1.0, (step - warm) / max(1, total - warm))
        return lr * 0.5 * (1 + math.cos(math.pi * p))
    return f


# --------------------------------------------------------------------- runs
def time_one_gpu_epoch(food, train_items, n_cls):
    """Speed-up study: one full epoch on a single GPU (same per-GPU batch). The weights are thrown away."""
    model, dev = wrap(make_net(n_cls, True), 1)
    opt = make_opt(model.net, LR_FIRST / 2)
    scaler = torch.amp.GradScaler("cuda")
    dl = loader(food, train_items, TRAIN_TF, PER_GPU_BATCH, True)
    secs, *_ = run_epoch(model, dev, dl, opt, scaler, lambda s: LR_FIRST / 2,
                         0, nn.CrossEntropyLoss(label_smoothing=0.1))
    del model, opt, dl
    torch.cuda.empty_cache()
    return secs


def first_run(food, train_items, test_items, n_cls, gpus):
    net = make_net(n_cls, True)
    model, dev = wrap(net, gpus)
    batch = PER_GPU_BATCH * max(gpus, 1) if not SMOKE else 8
    lr = LR_FIRST * batch / 192
    dl = loader(food, train_items, TRAIN_TF, batch, True)
    steps = len(dl)
    opt, scaler = make_opt(net, lr), torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    t_start = time.time()
    epochs, times, step = MIN_EPOCHS, [], 0
    sched = cosine(lr, steps, steps * epochs)     # epoch 1 = linear warm-up
    e = 0
    while e < epochs:
        secs, step, loss, seen = run_epoch(model, dev, dl, opt, scaler, sched, step, crit)
        times.append(secs)
        e += 1
        if e == 1 and not SMOKE:                   # pick 15-20 epochs from the measured speed
            m = secs / 60
            epochs = max(MIN_EPOCHS, min(MAX_EPOCHS, math.ceil(TARGET_MINUTES / m)))
            if epochs * m > MAX_MINUTES:
                epochs = max(5, int(MAX_MINUTES / m))
            sched = cosine(lr, steps, steps * epochs)
            log(f"epoch 1 took {secs:.1f}s -> training for {epochs} epochs")
        log(f"epoch {e}/{epochs}  loss {loss:.4f}  {secs:.1f}s  ({seen / secs:.0f} img/s)")
        if SMOKE and e >= 2:
            epochs = 2
    acc = evaluate(model, dev, food, test_items, gpus)
    minutes = (time.time() - t_start) / 60
    return net, acc, minutes, epochs, times


def retrain(food, ckpt, batch_csv, classes, train_items, test_items, gpus, batch_name):
    idx = {c: i for i, c in enumerate(classes)}
    rows = []
    with open(batch_csv, newline="") as f:
        for r in csv.DictReader(f):                # always take the class from the label column
            iid, lab = r["image_id"].strip(), r["label"].strip()
            if lab in idx and (Path(food) / "images" / f"{iid}.jpg").exists():
                rows.append((iid, idx[lab]))
    log(f"batch {batch_name}: {len(rows)} usable rows")
    batch_ids = {i for i, _ in rows}
    pool = [t for t in train_items if t[0] not in batch_ids]
    extra = random.Random(zlib.crc32(batch_name.encode())).sample(pool, min(RETRAIN_EXTRA, len(pool)))
    items = rows + extra

    net = make_net(len(classes), False)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model, dev = wrap(net, gpus)
    batch = PER_GPU_BATCH * max(gpus, 1) if not SMOKE else 8
    dl = loader(food, items, TRAIN_TF, batch, True)
    steps = len(dl)
    opt = make_opt(net, LR_RETRAIN)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    sched = cosine(LR_RETRAIN, min(100, steps), steps * RETRAIN_EPOCHS)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    t0, step = time.time(), 0
    epochs = RETRAIN_EPOCHS if not SMOKE else 1
    for e in range(epochs):
        secs, step, loss, seen = run_epoch(model, dev, dl, opt, scaler, sched, step, crit)
        log(f"retrain epoch {e + 1}/{epochs}  loss {loss:.4f}  {secs:.1f}s  ({seen / secs:.0f} img/s)")
    acc = evaluate(model, dev, food, test_items, gpus)
    return net, acc, (time.time() - t0) / 60, len(rows)


def main():
    run_t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = torch.cuda.device_count()
    log(f"GPUs available: {gpus} " + ", ".join(torch.cuda.get_device_name(i) for i in range(gpus)))
    log(f"torch {torch.__version__}, CPUs {os.cpu_count()}")

    food, cfg, split_py, batch_name, batch_csv, ckpt, prev = find_inputs()
    log(f"Food-101: {food}\nconfig: {cfg}\nbatch: {batch_name} ({batch_csv})\ncheckpoint: {ckpt}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    idx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids = run_split(split_py, cfg, food)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    train_items = [(i, idx[i.split("/")[0]]) for i in train_ids]
    test_items = [(i, idx[i.split("/")[0]]) for i in test_ids]
    if SMOKE:
        train_items, test_items = train_items[:64], test_items[:32]

    (OUT / "classes.txt").write_text("\n".join(classes))

    if ckpt is None:                                       # ---------- first run
        log("MODE: first run (no model.pt in the checkpoint dataset)")
        one = time_one_gpu_epoch(food, train_items, len(classes)) if gpus >= 2 and not SMOKE else None
        if one:
            log(f"1-GPU epoch time: {one:.1f}s")
        net, acc, minutes, epochs, times = first_run(food, train_items, test_items, len(classes), gpus)
        metrics = {
            "accuracy": round(acc, 4), "model_version": "build-0", "trained_on_batch": "none",
            "gpus": gpus, "train_minutes": round(minutes, 1), "student_id": STUDENT_ID,
            "epochs": epochs, "epoch_seconds_1gpu": round(one, 1) if one else None,
            "epoch_seconds_2gpu": round(times[0], 1),
            "epoch_seconds_2gpu_mean": round(sum(times) / len(times), 1),
        }
        (OUT / "train.txt").write_text("\n".join(train_ids))
        (OUT / "test.txt").write_text("\n".join(test_ids))
        sample = random.Random(113).sample(test_ids, min(200, len(test_ids)))
        with zipfile.ZipFile(OUT / "sample_test_200.zip", "w") as z:   # for testing /predict
            for i in sample:
                z.write(food / "images" / f"{i}.jpg", f"{i}.jpg")
    else:                                                  # ---------- retrain
        log("MODE: retrain from checkpoint")
        if batch_csv is None:
            sys.exit(f"retrain requested but batch '{batch_name}' csv not found")
        old = json.loads(Path(prev).read_text()) if prev else {}
        net, acc, minutes, n_rows = retrain(food, ckpt, batch_csv, classes, train_items,
                                            test_items, gpus, batch_name)
        metrics = dict(old)                                # keeps gpus + train_minutes of the first run
        metrics.update({"accuracy": round(acc, 4), "trained_on_batch": batch_name,
                        "model_version": "pending", "student_id": STUDENT_ID,
                        "retrain_minutes": round(minutes, 1), "retrain_rows": n_rows,
                        "previous_accuracy": old.get("accuracy")})

    torch.save(net.state_dict(), OUT / "model.pt")
    metrics["kaggle_run_minutes"] = round((time.time() - run_t0) / 60, 1)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics:", json.dumps(metrics))


if __name__ == "__main__":
    main()
