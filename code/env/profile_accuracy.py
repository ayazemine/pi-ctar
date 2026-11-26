"""Per-exit accuracy / FLOPs / latency / energy profiling of multi-exit models on a real GPU.

    # ResNet-50 / ImageNet: train exit heads once (backbone frozen), measure accuracy + profile
    python env/profile_accuracy.py --gpu 0 --model resnet50 --train-dir /data/imagenet/train --val-dir /data/imagenet/val
    # other device: reuse heads + accuracy, profile latency / energy only
    python env/profile_accuracy.py --gpu 1 --model resnet50 --skip-accuracy
    # BERT-base / GLUE SST-2 (needs transformers + datasets)
    python env/profile_accuracy.py --gpu 0 --model bert

One request = a batch of --batch-size inputs (default 32). Energy per request from the NVML total
energy counter (fallback: integrated power samples). If the device is calibrated, the dynamic
energy  E_dyn = E - (P_idle + alpha (T_s - T_a')) * latency  is stored as well (see energy_dyn).
Exits are ordered by cost; the last exit is the full model.
Output: configs/accuracy_profiles.json  (merged; per-device latency/energy under 'devices').
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.atomic_io import atomic_write_json, read_json  # noqa: E402
from utils.config import rel  # noqa: E402


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ================================================================ models
def build_resnet50_exits(torch, nn):
    import torchvision

    bb = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
    stages = [bb.layer1, bb.layer2, bb.layer3, bb.layer4]
    chans = [256, 512, 1024, 2048]
    heads = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 1000)) for c in chans[:3]])
    full_head = nn.Sequential(bb.avgpool, nn.Flatten(), bb.fc)

    class MultiExit(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.stages, self.heads, self.full_head = stem, nn.ModuleList(stages), heads, full_head

        def forward_to(self, x, k):
            x = self.stem(x)
            for i in range(k + 1):
                x = self.stages[i](x)
            return self.heads[k](x) if k < 3 else self.full_head(x)

        def features_all(self, x):
            out = []
            x = self.stem(x)
            for i in range(4):
                x = self.stages[i](x)
                out.append(x)
            return out

    return MultiExit(), 4


def _parquet_files(path) -> list[str] | None:
    """Hugging Face ILSVRC/imagenet-1k parquet shards: a glob ('raw/imagenet/data/train-*.parquet') or a
    directory of shards. Returns None for an ImageFolder directory."""
    import glob

    if any(ch in path for ch in "*?[") or path.endswith(".parquet"):
        files = sorted(glob.glob(path))
    elif os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    else:
        return None
    return files or None


def imagenet_loader(path, batch, shuffle, workers=8, limit=None):
    import torch
    import torchvision
    import torchvision.transforms as T

    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    files = _parquet_files(path)
    if files is not None:
        from env.parquet_images import ParquetImages

        ds = ParquetImages(files, tf, limit, shuffle)
        return torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=min(workers, len(files)),
                                           pin_memory=True, persistent_workers=False)
    ds = torchvision.datasets.ImageFolder(path, tf)
    if limit:
        idx = np.random.default_rng(0).permutation(len(ds))[:limit]
        ds = torch.utils.data.Subset(ds, idx.tolist())
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True)


def train_resnet_heads(model, args, dev, torch, nn):
    """Linear probes on the frozen backbone (standard protocol): one pass extracts the globally pooled
    stage-1..3 features of `head_train_limit` training images, then each Linear head is trained for
    `head_epochs` epochs with Adam + cosine decay on the cached features. (Online SGD over 3000 steps left
    the heads badly under-trained: 3.5 / 9.3 / 37 % top-1.)"""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    loader = imagenet_loader(args.train_dir, 256, True, limit=args.head_train_limit)
    feats, labels = [[], [], []], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            fs = model.features_all(x.to(dev, non_blocking=True))
            for k in range(3):
                feats[k].append(model.heads[k][1](model.heads[k][0](fs[k])).half())   # pool + flatten
            labels.append(y.to(dev))
            if (i + 1) % 100 == 0:
                print(f"[heads] features of {(i + 1) * 256} images", flush=True)
    y_all = torch.cat(labels)
    n = len(y_all)
    print(f"[heads] {n} training images cached", flush=True)
    ce = nn.CrossEntropyLoss()
    bs = 1024
    for k in range(3):
        X = torch.cat(feats[k])
        mu, sd = X.float().mean(0), X.float().std(0) + 1e-6
        lin = model.heads[k][2]
        for p in lin.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-6)
        steps = args.head_epochs * ((n + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for ep in range(args.head_epochs):
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for j in range(0, n, bs):
                idx = perm[j:j + bs]
                z = (X[idx].float() - mu) / sd
                loss = ce(lin(z), y_all[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            if (ep + 1) % 5 == 0:
                print(f"[heads] exit {k} epoch {ep + 1}/{args.head_epochs} loss {tot / n:.3f}", flush=True)
        with torch.no_grad():                  # fold the standardisation into the Linear layer
            W = lin.weight / sd
            lin.bias -= W @ mu
            lin.weight.copy_(W)
        for p in lin.parameters():
            p.requires_grad_(False)
        del X


def eval_resnet_acc(model, args, dev, torch):
    loader = imagenet_loader(args.val_dir, 256, False, limit=args.val_limit)
    correct, n = np.zeros(4), 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            feats = model.features_all(x)
            for k in range(4):
                logits = model.heads[k](feats[k]) if k < 3 else model.full_head(feats[3])
                correct[k] += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return (correct / n).tolist()


def build_bert_exits(torch, nn, args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = args.bert_checkpoint
    tok = AutoTokenizer.from_pretrained(name)
    full = AutoModelForSequenceClassification.from_pretrained(name)
    exit_layers = [3, 6, 9, 12]
    hid = full.config.hidden_size
    heads = nn.ModuleList([nn.Linear(hid, full.config.num_labels) for _ in exit_layers[:-1]])

    import copy

    def truncated_bert(L: int):
        """View of full.bert with only the first L encoder layers (shared weights, no pooler).
        The library handles the attention mask itself -> independent of transformers internals
        (get_extended_attention_mask / layer call signatures changed in transformers 5)."""
        bert = full.bert
        enc = copy.copy(bert.encoder)
        enc._modules = dict(bert.encoder._modules)
        enc._modules["layer"] = nn.ModuleList(list(bert.encoder.layer)[:L])
        view = copy.copy(bert)
        view._modules = dict(bert._modules)
        view._modules["encoder"] = enc
        view._modules["pooler"] = None
        return view

    views = [truncated_bert(L) for L in exit_layers[:-1]]

    class MultiExitBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.full, self.heads = full, heads
            self._views = views          # plain list: shares parameters, not registered twice

        def hidden_all(self, ids, mask):
            out = self.full.bert(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            return out.hidden_states, out.pooler_output

        def forward_to(self, ids, mask, k):
            if k == len(exit_layers) - 1:
                return self.full(input_ids=ids, attention_mask=mask).logits
            h = self._views[k](input_ids=ids, attention_mask=mask).last_hidden_state
            return self.heads[k](h[:, 0])

    return MultiExitBert(), tok, exit_layers


# ================================================================ measurement
class EnergyMeter:
    def __init__(self, gpu):
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.counter = True
        except pynvml.NVMLError:
            self.counter = False

    def temp(self):
        return float(self.nv.nvmlDeviceGetTemperature(self.h, self.nv.NVML_TEMPERATURE_GPU))

    def measure(self, fn, n_iters):
        temps, powers, stop = [], [], {"v": False}

        def sampler():
            while not stop["v"]:
                temps.append(self.temp())
                powers.append(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0)
                time.sleep(0.02)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.counter else None
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn()
        el = time.perf_counter() - t0
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.counter else None
        stop["v"] = True
        th.join()
        energy = (e1 - e0) / 1000.0 if self.counter else float(np.mean(powers)) * el
        return el / n_iters, energy / n_iters, float(np.mean(temps)) if temps else float("nan")


def energy_dyn(cal: dict, energy_j, temp_c, latency_ms) -> list[float]:
    """Dynamic energy per request above idle and leakage, with the calibrated junction-offset model:
    leakage alpha (T_s - T_a'), sink T_s = T - R_jc P (P = E / latency), T_a' = T_amb_calib + T_amb_offset.
    NOTE: T_amb_calib is the room temperature passed to calibrate_gpu.py; profile at the same room temperature."""
    Ta = cal["T_amb_calib"] + cal.get("T_amb_offset", 0.0)
    out = []
    for e, t, l in zip(energy_j, temp_c, latency_ms):
        P = e / (l / 1000.0)
        Ts = t - cal.get("R_jc", 0.0) * P
        out.append(max(0.0, e - (cal["P_idle"] + cal["alpha"] * max(0.0, Ts - Ta)) * l / 1000.0))
    return out


def flops_of(fn, torch):
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        fn()
    return float(fc.get_total_flops())


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", choices=["resnet50", "bert"], required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="configs/accuracy_profiles.json")
    ap.add_argument("--calibration", default="configs/calibration.json")
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--val-dir", default=None)
    ap.add_argument("--head-epochs", type=int, default=30, help="linear-probe epochs on cached features")
    ap.add_argument("--head-train-limit", type=int, default=200000)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--bert-checkpoint", default="textattack/bert-base-uncased-SST-2")
    ap.add_argument("--n-warmup", type=int, default=20)
    ap.add_argument("--n-iters", type=int, default=200)
    ap.add_argument("--cloud", action="store_true", help="store this device as the 'cloud' reference profile")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import pynvml
    import torch
    import torch.nn as nn

    dev = torch.device("cuda:0")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    name = pynvml.nvmlDeviceGetName(h)
    name = name.decode() if isinstance(name, bytes) else name
    dkey = _slug(name)
    art = rel("runs/artifacts/exit_heads")
    os.makedirs(art, exist_ok=True)
    out = read_json(rel(args.out), {}) or {}
    if out.get("placeholder"):
        out = {}
    out["placeholder"] = False

    if args.model == "resnet50":
        pkey = "resnet50_imagenet"
        model, K = build_resnet50_exits(torch, nn)
        model = model.to(dev)
        heads_path = os.path.join(art, "resnet50_heads.pt")
        if os.path.exists(heads_path):
            model.heads.load_state_dict(torch.load(heads_path, map_location=dev))
        elif not args.skip_accuracy:
            if not args.train_dir:
                raise SystemExit("--train-dir needed to train exit heads (or provide runs/artifacts/exit_heads/resnet50_heads.pt)")
            train_resnet_heads(model, args, dev, torch, nn)
            torch.save(model.heads.state_dict(), heads_path)
        acc = None if args.skip_accuracy else eval_resnet_acc(model, args, dev, torch)
        x = torch.randn(args.batch_size, 3, 224, 224, device=dev)
        x1 = torch.randn(1, 3, 224, 224, device=dev)
        fns = [lambda k=k: model.forward_to(x, k) for k in range(K)]
        flop_fns = [lambda k=k: model.forward_to(x1, k) for k in range(K)]
    else:
        pkey = "bert_base_sst2"
        model, tok, exit_layers = build_bert_exits(torch, nn, args)
        model = model.to(dev).eval()
        K = len(exit_layers)
        heads_path = os.path.join(art, "bert_heads.pt")
        acc = None
        if os.path.exists(heads_path):
            model.heads.load_state_dict(torch.load(heads_path, map_location=dev))
        if not args.skip_accuracy:
            from datasets import load_dataset

            ds = load_dataset("nyu-mll/glue", "sst2")       # bare "glue" is rejected by huggingface_hub >= 1
            if not os.path.exists(heads_path):
                opt = torch.optim.AdamW(model.heads.parameters(), lr=1e-3)
                for p in model.full.parameters():
                    p.requires_grad_(False)
                tr = ds["train"].shuffle(seed=0).select(range(min(20000, len(ds["train"]))))
                for i in range(0, len(tr), 64):
                    b = tr[i:i + 64]
                    enc = tok(b["sentence"], padding="max_length", truncation=True, max_length=128, return_tensors="pt").to(dev)
                    y = torch.tensor(b["label"], device=dev)
                    with torch.no_grad():
                        hs, _ = model.hidden_all(enc["input_ids"], enc["attention_mask"])
                    loss = sum(nn.functional.cross_entropy(model.heads[j](hs[exit_layers[j]][:, 0]), y) for j in range(K - 1))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                torch.save(model.heads.state_dict(), heads_path)
            va = ds["validation"]
            correct, n = np.zeros(K), 0
            with torch.no_grad():
                for i in range(0, len(va), 128):
                    b = va[i:i + 128]
                    enc = tok(b["sentence"], padding="max_length", truncation=True, max_length=128, return_tensors="pt").to(dev)
                    y = torch.tensor(b["label"], device=dev)
                    hs, _ = model.hidden_all(enc["input_ids"], enc["attention_mask"])
                    for j in range(K):
                        logits = model.heads[j](hs[exit_layers[j]][:, 0]) if j < K - 1 else \
                            model.full(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
                        correct[j] += (logits.argmax(1) == y).sum().item()
                    n += len(y)
            acc = (correct / n).tolist()
        enc = tok(["a profiling sentence"] * args.batch_size, padding="max_length", max_length=128, return_tensors="pt").to(dev)
        enc1 = tok(["a profiling sentence"], padding="max_length", max_length=128, return_tensors="pt").to(dev)
        fns = [lambda k=k: model.forward_to(enc["input_ids"], enc["attention_mask"], k) for k in range(K)]
        flop_fns = [lambda k=k: model.forward_to(enc1["input_ids"], enc1["attention_mask"], k) for k in range(K)]

    model.eval()
    meter = EnergyMeter(args.gpu)
    lat, en, tmp, flops = [], [], [], []
    with torch.no_grad():
        for k in range(K):
            flops.append(flops_of(flop_fns[k], torch) * args.batch_size)

            def run(k=k):
                fns[k]()
                torch.cuda.synchronize()

            for _ in range(args.n_warmup):
                run()
            l, e, t = meter.measure(run, args.n_iters)
            lat.append(1000 * l)
            en.append(e)
            tmp.append(t)
            print(f"[profile] {pkey} exit {k}: {1000 * l:.2f} ms/request, {e:.3f} J/request, {t:.1f} degC", flush=True)

    prof = out.setdefault(pkey, {"exits": [], "devices": {}})
    if acc is not None:
        prof["exits"] = [{"name": f"exit{k + 1}", "acc": float(acc[k]), "flops": float(flops[k])} for k in range(K)]
    elif not prof.get("exits"):
        raise SystemExit("no accuracy yet: run once without --skip-accuracy")
    entry = {"latency_ms": lat, "energy_j": en, "temp_c_mean": tmp, "batch_size": args.batch_size,
             "energy_counter": meter.counter, "profiled_at": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name}
    cal = (read_json(rel(args.calibration), {}) or {}).get("devices", {}).get(dkey)
    if cal:
        entry["energy_dyn_j"] = energy_dyn(cal, en, tmp, lat)
    else:
        print("[WARN] device not calibrated yet -> energy_dyn_j missing (simulator falls back to total energy)")
    if args.cloud:
        prof["cloud"] = {"latency_ms": lat, "energy_j": en, "device": dkey}
    else:
        prof["devices"][dkey] = entry
    atomic_write_json(rel(args.out), out)
    print(f"[OK] {pkey} profile for {dkey} written to {args.out}")


if __name__ == "__main__":
    main()
