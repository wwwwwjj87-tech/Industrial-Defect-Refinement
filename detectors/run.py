from pathlib import Path
import os, sys, json, hashlib, time, csv, io, gc, random, statistics, contextlib, platform
import numpy as np, torch, torchvision, cv2
from PIL import Image
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import network, TinyUNetRefiner
from supervised import (
    CFG,
    letterbox_pair,
    Sample,
    compute_ssn_loss,
    GRID_THRESHOLDS,
    IMAGENET_STD,
    SuperSimpleNet,
    attach_valid_generator,
    MTSuperSimpleTrainDataset,
    IMAGENET_MEAN,
)
from upstream import build_patchcore, pc_sampler, predict_raw_maps_and_scores

import splits, supervised
from preprocessing import binary_mask

dataset, fold = "ksdd2", 0
D = torch.device("cuda")
root = Path(__file__).resolve().parent

H, W = 640, 256
grid = GRID_THRESHOLDS

plans = {"SSN": ["A1", "A2", "A3", "B1", "B2"], "PC": ["A4", "A5", "A6"]}
names = dict(
    A1="none", A2="R1", A3="Tiny", A4="none", A5="R1", A6="Tiny", B1="RGB-only", B2="Coarse-only"
)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, fn):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".part")
    with tmp.open("wb") as f:
        fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def js(p, x):
    write(p, lambda f: f.write(json.dumps(x, allow_nan=False, indent=2).encode()))


def get(p):
    return json.loads(p.read_text())


def table(p, rows):
    t = io.StringIO()
    c = csv.DictWriter(t, fieldnames=rows[0])
    c.writeheader()
    c.writerows(rows)
    write(p, lambda f: f.write(t.getvalue().encode()))


def seed(n=43):
    torch.manual_seed(n)
    np.random.seed(n)
    random.seed(n)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def save(p, x):
    write(p, lambda f: torch.save(x, f))
    js(p.with_suffix(".sha.json"), digest(p))


def valid(p):
    try:
        return p.exists() and digest(p) == get(p.with_suffix(".sha.json"))
    except (OSError, ValueError):
        return False


def load(p):
    if not valid(p):
        raise ValueError(f"Checksum failed: {p}")
    return torch.load(p, weights_only=True, map_location="cpu")


def state(net):
    return {
        k: v.detach().cpu().clone()
        for k, v in net.state_dict().items()
        if not k.startswith("feature_extractor.")
    }


def put(net, s):
    missing, extra = net.load_state_dict(s, strict=False)
    assert not extra and all(k.startswith("feature_extractor.") for k in missing)


def resume(tag):
    for p in sorted((out / tag).glob("resume*.pt"), key=lambda p: p.name, reverse=True):
        if valid(p):
            print(tag, "restore", p.name)
            return load(p)
        print("Damaged checkpoint, trying previous", p)


def checkpoint(tag, ep, obj):
    p = out / tag / f"resume{ep:04}.pt"
    save(p, obj)
    if not valid(p):
        raise IOError(str(p))
    for q in sorted(p.parent.glob("resume*.pt"), reverse=True)[2:]:
        q.unlink(missing_ok=True)
        q.with_suffix(".sha.json").unlink(missing_ok=True)
    print(tag, "Drive checkpoint", ep, flush=True)


def split():
    if dataset != "ksdd2":
        return splits.samples(data, dataset, fold, smoke=smoke)
    sp = get(root.parent / "datasets/ksdd2_split.json")
    sets = {}
    for k, t, n, a in [("train", "train", 1865, 197), ("dev", "val", 466, 49)]:
        seq = [
            Sample(data / r["image"], data / r["mask"], r["positive"], Path(r["image"]).stem)
            for r in sp[t]
        ]
        assert len(seq) == n and sum(x.is_positive for x in seq) == a
        if smoke:
            seq = [x for x in seq if x.is_positive][:2] + [x for x in seq if not x.is_positive][
                :2
            ]
        sets[k] = seq
    assert not set(x.name for x in sets["train"]) & set(x.name for x in sets["dev"])
    assert len(set(x.name for l in sets.values() for x in l)) == (8 if smoke else 2331)
    return sets


def gt(s):
    with Image.open(s.mask_path) as m:
        g = np.asarray(binary_mask(m)) > 0
    assert g.any() == s.is_positive, s.name
    return g


def samples_test():
    if smoke:
        return sets["dev"]
    if dataset != "ksdd2":
        return splits.samples(data, dataset, fold, test=True)["test"]
    rows = []
    for p in sorted((data / "test").glob("*_GT.png")):
        s = p.name[:-7]
        with Image.open(p) as m:
            pos = bool(np.asarray(binary_mask(m)).any())
        rows.append(Sample(p.with_name(s + ".png"), p, pos, s))
    assert len(rows) == 1004 and sum(t.is_positive for t in rows) == 110
    return rows


class Images:
    def __init__(self, seq):
        self.seq = seq
        n = len(seq)
        self.box = []
        self.x = torch.zeros(n, 3, H, W, dtype=torch.uint8)
        self.y = torch.full((n, H, W), 255, dtype=torch.uint8)
        for i, s in enumerate(seq):
            with Image.open(s.image_path) as im, Image.open(s.mask_path) as m:
                assert im.size == m.size
                a, g, x, y, w, h, oh, ow = letterbox_pair(
                    im.convert("RGB"), binary_mask(m), (W, H)
                )
                self.box.append((x, y, w, h, oh, ow))
                self.x[i, :, y : y + h, x : x + w] = torch.from_numpy(np.array(a)).permute(
                    2, 0, 1
                )
                self.y[i, y : y + h, x : x + w] = torch.from_numpy(np.array(g) > 0)
        self.x = self.x.to(D)
        self.y = self.y.to(D)

    def batch(self, idx):
        valid = self.y[idx] != 255
        x = (self.x[idx].float() / 255 - mu) / sd
        return x * valid[:, None], valid


def restored(a, box):
    x, y, w, h, oh, ow = box
    q = a[y : y + h, x : x + w]
    if (h, w) != (oh, ow):
        q = F.interpolate(q[None, None], (oh, ow), mode="bilinear", align_corners=False)[0, 0]
    return q


def ssn():
    seed()
    net = SuperSimpleNet(image_size=(H, W), config=CFG.copy())
    return (attach_valid_generator(net) if dataset == "ksdd2" else net).to(D)


def train_ssn():
    target = out / "SSN/final.pt"
    if valid(target):
        print("SSN training complete")
        return
    net = ssn()
    opt, sch = net.get_optimizers()
    sc = torch.amp.GradScaler(
        "cuda", init_scale=256.0 if dataset == "ksdd2" or smoke else 65536.0
    )
    ds = MTSuperSimpleTrainDataset(sets["train"])
    start = 1
    best = None
    st = resume("SSN")
    if st:
        put(net, st["net"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        sc.load_state_dict(st["sc"])
        ds.rng.bit_generator.state = st["rng"]
        best = st.get("best")
        if dataset != "ksdd2":
            torch.set_rng_state(st["torch_rng"])
            torch.cuda.set_rng_state(st["gpu_rng"])
        ds.neg_freq = st["freq"].numpy()
        start = st["epoch"] + 1
        del st
    for ep in range(start, E + 1):
        if dataset == "ksdd2":
            seed(43000 + ep)
        net.train()
        ds.on_epoch_start(ep)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=4,
            num_workers=0 if smoke or os.name == "nt" else 2,
            pin_memory=True,
            multiprocessing_context=None if smoke or os.name == "nt" else "fork",
        )
        t = time.time()
        opt.zero_grad(set_to_none=True)
        losses = []
        steps = 0
        for j, b in enumerate(loader):
            loss, _ = compute_ssn_loss(net, b, D, True)
            if not torch.isfinite(loss):
                raise ArithmeticError("SSN loss")
            sc.scale(loss / min(8, len(loader) - j // 8 * 8)).backward()
            losses.append(loss.item())
            if (j + 1) % 8 == 0 or j + 1 == len(loader):
                sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                before = sc.get_scale()
                sc.step(opt)
                sc.update()
                steps += int(sc.get_scale() >= before)
                opt.zero_grad(set_to_none=True)
        if not steps:
            raise RuntimeError("SSN no updates")
        sch.step()
        print(
            f"SSN {ep}/{E} loss={np.mean(losses):.5f} steps={steps} {time.time()-t:.1f}s",
            flush=True,
        )
        # KSDD1 selects the upstream checkpoint on the inner development set.
        if dataset in ("mt", "ksdd1") and (ep % 4 == 0 or ep == E):
            dev = Images(sets["dev"])
            net.eval()
            coarse, scores = infer("SSN", net, dev, batch=4)
            neg = sorted(
                [float(v) for v, r in zip(scores, dev.seq) if not r.is_positive], reverse=True
            )
            candidate = max(sweep(ep, dev, coarse, scores > neg[len(neg) // 20]), key=rank)
            if best is None or (candidate["dice"] > best["dice"] if dataset == "mt" else rank(candidate) > rank(best)):
                best = candidate
                save(out / "SSN" / f"selected_{ep}.pt", state(net))
            del dev, coarse, scores
        if ep % (5 if dataset == "ksdd2" else 4) == 0 or ep in (1, E):
            checkpoint(
                "SSN",
                ep,
                dict(
                    epoch=ep,
                    net=state(net),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    sc=sc.state_dict(),
                    best=best,
                    torch_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    rng=ds.rng.bit_generator.state,
                    freq=torch.tensor(ds.neg_freq),
                ),
            )
    if dataset == "mt":
        # The downstream MT study used epoch 300, even if another epoch wins on dev.
        js(out / "SSN/selection.json", dict(epoch=E, development_best=best))
    if dataset == "ksdd1":
        js(out / "SSN/selection.json", best)
        save(target, load(out / "SSN" / f"selected_{best['epoch']}.pt"))
    else:
        save(target, state(net))


def sample(a, p):
    s = pc_sampler.ApproximateGreedyCoresetSampler(
        percentage=p, device=D, number_of_starting_points=10, dimension_to_project_features_to=128
    )
    with open(os.devnull, "w") as f, contextlib.redirect_stderr(f):
        return s.run(a)


def pcnet():
    return build_patchcore((3, H, W), D)


def blocks():
    ids = [i for i, s in enumerate(sets["train"]) if not s.is_positive]
    np.random.default_rng(43).shuffle(ids)
    if dataset != "ksdd2":
        return [sorted(ids[i :: (2 if smoke else 5)]) for i in range(2 if smoke else 5)]
    return [list(map(int, g)) for g in np.array_split(ids, 2 if smoke else 5)]


def bank():
    groups = blocks()
    if all(valid(out / f"PC/bank{k}.pt") for k in range(-1, len(groups))):
        return
    if dataset != "ksdd2":
        # Fit the full bank and each leave-fold-out bank independently in image order.
        for k in range(-1, len(groups)):
            p = out / f"PC/bank{k}.pt"
            if valid(p):
                continue
            excluded = set(groups[k]) if k >= 0 else set()
            ids = [
                i for i, r in enumerate(sets["train"]) if not r.is_positive and i not in excluded
            ]
            net = build_patchcore((3, H, W), D, seed=43 + max(k, 0))
            net.forward_modules.eval()
            parts = []
            for j in range(0, len(ids), 64):
                im = Images([sets["train"][i] for i in ids[j : j + 64]])
                arr = []
                for i in range(0, len(im.seq), 4):
                    x, v = im.batch(slice(i, i + 4))
                    z, sh = net._embed(x, provide_patch_shapes=True)
                    keep = (
                        F.interpolate(v[:, None].float(), sh[0], mode="nearest")
                        .flatten()
                        .cpu()
                        .numpy()
                        > 0
                    )
                    arr.append(np.asarray(z)[keep])
                parts.append(sample(np.concatenate(arr), 0.05))
                print("PatchCore bank", k, min(j + 64, len(ids)), len(ids), flush=True)
                del im, arr
            a = sample(np.concatenate(parts), 0.20)
            assert len(a) > 0
            save(p, torch.from_numpy(a))
            del parts, net, a
            free()
        return
    net = pcnet()
    parts = []
    for f, ids in enumerate(groups):
        for j in range(0, len(ids), 64):
            p = out / f"PC/f{f}_block{j:04}.pt"
            if not valid(p):
                seed(43 + j + f * 1000)
                im = Images([sets["train"][i] for i in ids[j : j + 64]])
                arr = []
                for i in range(0, len(im.seq), 4):
                    x, v = im.batch(slice(i, i + 4))
                    z, sh = net._embed(x, provide_patch_shapes=True)
                    keep = (
                        F.interpolate(v[:, None].float(), sh[0], mode="nearest")
                        .flatten()
                        .cpu()
                        .numpy()
                        > 0
                    )
                    arr.append(np.asarray(z)[keep])
                a = np.concatenate(arr)
                del arr, im
                q = sample(a, 0.05)
                assert len(q) == int(len(a) * 0.05)
                save(p, torch.from_numpy(q))
                del a, q
            parts.append((f, load(p)))
            print("PC fold", f, "normal", min(j + 64, len(ids)), len(ids), flush=True)
    for k in range(-1, len(groups)):
        p = out / f"PC/bank{k}.pt"
        if valid(p):
            continue
        seed(430 + k)
        print("PC merge, excluded fold", k, flush=True)
        a = sample(torch.cat([x for f, x in parts if f != k]).numpy(), 0.20)
        assert a.shape[1] == 1024 and len(a) > 0
        save(p, torch.from_numpy(a))
        print("bank", a.shape)


def detector(u):
    if u == "SSN":
        n = ssn()
        put(n, load(out / "SSN/final.pt"))
        return n.eval()
    n = pcnet()
    fit(n, -1)
    return n


def fit(n, k):
    n.anomaly_scorer.fit(detection_features=[load(out / f"PC/bank{k}.pt").numpy()])


@torch.no_grad()
def raw(u, n, x, v):
    if u == "SSN":
        m, s = n(x)
        return m[:, 0].sigmoid(), s.sigmoid().reshape(-1)
    m, s = predict_raw_maps_and_scores(n, x, v.cpu().numpy())
    return torch.from_numpy(m).to(D), torch.from_numpy(s).to(D)


def norm(u, m, c):
    return m if u == "SSN" else ((m - c["low"]) / (c["high"] - c["low"])).clamp(0, 1)


def flip(t, boxes, ids):
    for j, key in enumerate(ids):
        i, f = divmod(int(key), 4)
        if f:
            x, y, w, h, *_ = boxes[i]
            a = t[j, ..., y : y + h, x : x + w]
            a.copy_(a.flip(([-2], [-1], [-2, -1])[f - 1]))
    return t


def infer(u, n, im, batch=None):
    batch = batch or (8 if dataset == "mt" and u == "SSN" else 4)
    maps = []
    scores = []
    for i in range(0, len(im.seq), batch):
        m, s = raw(u, n, *im.batch(slice(i, i + batch)))
        maps.append(m)
        scores.append(s.cpu())
    a = torch.cat(maps)
    b = torch.cat(scores)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a, b


def prepare(u):
    path = out / u / "dev.pt"
    train = out / u / "cache"
    net = detector(u)
    if not valid(path):
        im = Images(sets["dev"])
        m, s = infer(u, net, im)
        neg = sorted([float(v) for v, r in zip(s, im.seq) if not r.is_positive], reverse=True)
        c = {"tau": neg[len(neg) // 20]}
        if u == "PC":
            low, high = np.quantile(m[im.y != 255].cpu().numpy(), [0.05, 0.995])
            assert high > low
            c.update(low=float(low), high=float(high))
        save(path, dict(coarse=norm(u, m, c).cpu(), scores=s, cal=c))
        del m, im
    z = load(path)
    c = z["cal"]
    js(out / u / "cal.json", c)
    del z
    ids = list(range(len(sets["train"])))
    jobs = (
        [(-1, ids)]
        if u == "SSN"
        else [(-1, [i for i in ids if sets["train"][i].is_positive])] + list(enumerate(blocks()))
    )
    for k, g in jobs:
        if k >= 0:
            fit(net, k)
        for j in range(0, len(g), 32):
            key = g[j : j + 32]
            p = train / f"{k}_{j:04}.pt"
            if valid(p):
                continue
            im = Images([sets["train"][i] for i in key])
            if u == "SSN" and dataset in ("mt", "ksdd1"):
                # The original cache batches consecutive (image, flip) pairs.
                bs = 8 if dataset == "mt" else 4
                chunks = []
                for st in range(0, len(key) * 4, bs):
                    ids = list(range(st, min(st + bs, len(key) * 4)))
                    x, v = im.batch([i // 4 for i in ids])
                    flip(x, im.box, ids)
                    chunks.append(raw(u, net, x, v)[0].half().cpu())
                save(p, dict(ids=key, coarse=torch.cat(chunks).reshape(len(key), 4, H, W)))
                del im, chunks, x, v
                continue
            a = []
            for f in range(4):
                idx = [i * 4 + f for i in range(len(key))]
                x = im.x.clone()
                flip(x, im.box, idx)
                im.x, x = x, im.x
                m, _ = infer(u, net, im)
                a.append(norm(u, m, c).half().cpu())
                im.x = x
            save(p, dict(ids=key, coarse=torch.stack(a, 1)))
            del im, a, m, x
            print(u, "train cache", k, min(j + 32, len(g)), len(g), flush=True)


def cache(u):
    m = torch.empty(len(sets["train"]), 4, H, W, dtype=torch.float16, device=D)
    seen = []
    for p in sorted((out / u / "cache").glob("*.pt")):
        r = load(p)
        seen += r["ids"]
        m[r["ids"]] = r["coarse"].to(D)
    assert sorted(seen) == list(range(len(m)))
    return m.flatten(0, 1)


def ref(tag):
    seed()
    n = TinyUNetRefiner() if names[tag] == "Tiny" else network("R1", 43)
    assert sum(p.numel() for p in n.parameters()) == (30002 if names[tag] == "Tiny" else 29122)
    return n.to(D)


def logits(tag, n, x, m):
    if names[tag] == "Tiny":
        return n(x, m[:, None])
    if tag == "B1":
        m = torch.zeros_like(m)
    if tag == "B2":
        x = torch.zeros_like(x)
    return n(torch.cat((x, m[:, None]), 1))


@torch.no_grad()
def predict(tag, n, im, coarse, alarm):
    if n is None:
        return coarse
    n.eval()
    m = torch.zeros_like(coarse)
    keys = torch.where(alarm)[0].tolist()
    for j in range(0, len(keys), 8):
        ii = keys[j : j + 8]
        m[ii] = logits(tag, n, im.batch(ii)[0], coarse[ii]).softmax(1)[:, 1]
    return m


def sweep(ep, im, m, alarm):
    ds = []
    fps = []
    for i, s in enumerate(im.seq):
        if not s.is_positive:
            continue
        g = gt(s)
        q = restored(m[i], im.box[i]).cpu().numpy()
        assert np.isfinite(q).all()
        hist = np.bincount(
            np.searchsorted(np.asarray(grid, np.float32), q.ravel(), side="left"), minlength=9
        )
        pos = np.bincount(
            np.searchsorted(np.asarray(grid, np.float32), q[g], side="left"), minlength=9
        )
        a = hist[::-1].cumsum()[::-1][1:] * int(alarm[i])
        tp = pos[::-1].cumsum()[::-1][1:] * int(alarm[i])
        ds.append(2 * tp / (a + g.sum()))
        fps.append(a - tp)
    return [
        dict(epoch=ep, tau_pix=t, dice=float(v), fp=int(fp))
        for t, v, fp in zip(grid, np.mean(ds, 0), np.sum(fps, 0))
    ]


def rank(row):
    return (row["dice"], -row["fp"], row["tau_pix"], -row["epoch"])


def trained(tag):
    p = out / tag
    return (p / "lock.json").exists() and (names[tag] == "none" or valid(p / "best.pt"))


def train_ref(tag, im, coarse, dev, dm, alarm):
    path = out / tag
    net = ref(tag)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, R)
    st = resume(tag)
    history = []
    best = None
    start = 1
    if st:
        put(net, st["net"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        history = st["history"]
        best = st["best"]
        start = st["epoch"] + 1
        del st
    weights = torch.tensor([1.0, 5.0], device=D)
    for ep in range(start, R + 1):
        net.train()
        t = time.time()
        losses = []
        order = np.random.default_rng(
            (43000 if dataset == "ksdd2" else 43 * 1009) + ep
        ).permutation(len(coarse))
        for j in range(0, len(order), 8):
            keys = order[j : j + 8]
            idx = torch.as_tensor(keys, device=D)
            x = flip(im.batch(idx // 4)[0], im.box, keys)
            y = flip(im.y[idx // 4], im.box, keys)
            opt.zero_grad(set_to_none=True)
            if j == 0:
                first = next(net.parameters())
                before = first.detach().clone()
            if dataset == "ksdd1" and tag in ("A3", "A5", "A6"):
                # Original 4 x 2 accumulation, normalized over the entire update.
                denom = ((y == 0).sum() + 5 * (y == 1).sum()).clamp_min(1)
                loss = torch.zeros((), device=D)
                for off in range(0, len(idx), 4):
                    sl = slice(off, off + 4)
                    part = F.cross_entropy(
                        logits(tag, net, x[sl], coarse[idx[sl]].float()),
                        y[sl].long(), weight=weights, ignore_index=255, reduction="sum"
                    ) / denom
                    part.backward()
                    loss += part.detach()
            else:
                loss = F.cross_entropy(
                    logits(tag, net, x, coarse[idx].float()),
                    y.long(), weight=weights, ignore_index=255,
                )
                loss.backward()
            opt.step()
            losses.append(loss.detach())
            if j == 0:
                assert (before - first).abs().max().item() > 0
        avg = torch.stack(losses).mean().item()
        assert np.isfinite(avg)
        sch.step()
        if ep % 2 == 0 or smoke:
            rows = sweep(ep, dev, predict(tag, net, dev, dm, alarm), alarm)
            history += rows
            if max(rows, key=rank)["epoch"] == max(history, key=rank)["epoch"]:
                best = state(net)
        checkpoint(
            tag,
            ep,
            dict(
                epoch=ep,
                net=state(net),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                history=history,
                best=best,
            ),
        )
        print(
            tag,
            ep,
            "/",
            R,
            "loss",
            round(avg, 6),
            "best dev",
            max(history, key=rank) if history else "-",
            round(time.time() - t, 1),
            "s",
            flush=True,
        )
    save(path / "best.pt", best)
    table(path / "grid.csv", history)
    js(path / "lock.json", max(history, key=rank))


def train_group(u):
    tags = plans[u]
    if all(trained(tag) for tag in tags):
        print(u, "all training already finished")
        return
    prepare(u)
    free()
    z = load(out / u / "dev.pt")
    alarm = z["scores"] > z["cal"]["tau"]
    dev = Images(sets["dev"])
    dm = z["coarse"].to(D)
    epoch = E if u == "SSN" else 0
    if u == "SSN" and dataset == "ksdd1":
        epoch = get(out / "SSN/selection.json")["epoch"]
    rows = sweep(epoch, dev, dm, alarm)
    table(out / tags[0] / "grid.csv", rows)
    js(out / tags[0] / "lock.json", max(rows, key=rank))
    im = Images(sets["train"])
    m = cache(u)
    for tag in tags[1:]:
        if not trained(tag):
            train_ref(tag, im, m, dev, dm, alarm)
            free()


def selected(tag):
    if names[tag] == "none":
        return None
    n = ref(tag)
    put(n, load(out / tag / "best.pt"))
    return n.eval()


def metrics(rows):
    pos = [r for r in rows if r["gt"]]
    neg = [r for r in rows if not r["gt"]]

    def measure(group):
        hit = [r for r in group if r["alarm"]]
        n = len(group)
        m = len(hit)
        if not n:
            return dict(n=0, alarmed=0)
        avg = lambda a, k: statistics.mean(r[k] for r in a) if a else None
        d = avg(group, "dice")
        c = avg(hit, "dice")
        rec = m / n
        assert abs(d - rec * (c or 0)) < 1e-8
        return dict(
            n=n,
            alarmed=m,
            recall=rec,
            dice=d,
            conditional=c,
            miss_loss=1 - rec,
            localization_loss=rec - d,
            mape_pct=avg(group, "ape_pct"),
            median_ape_pct=statistics.median(r["ape_pct"] for r in group),
            alarm_mape_pct=avg(hit, "ape_pct"),
            alarm_median_pct=statistics.median(r["ape_pct"] for r in hit) if hit else None,
            gt2x=sum(r["pred"] > 2 * r["gt"] for r in group),
            zero_overlap=sum(not r["tp"] for r in group),
            bg_fp=sum(r["fp"] for r in group),
        )

    res = measure(pos)
    res.update({"small_" + k: v for k, v in measure([r for r in pos if r["small"]]).items()})
    return dict(
        res,
        normal_n=len(neg),
        normal_alarm=sum(r["alarm"] for r in neg),
        normal_nonempty=sum(r["pred"] > 0 for r in neg),
        normal_fp=sum(r["fp"] for r in neg),
    )


@torch.no_grad()
def evaluate(u, seq, cut):
    path = out / u / "held.pt"
    im = Images(seq)
    c = get(out / u / "cal.json")
    if not valid(path):
        n = detector(u)
        m, s = infer(u, n, im)
        save(path, dict(coarse=norm(u, m, c).cpu(), scores=s))
        del n, m
    z = load(path)
    co = z["coarse"].to(D)
    scores = z["scores"]
    alarm = scores > c["tau"]
    summ = []
    for tag in plans[u]:
        lock = get(out / tag / "lock.json")
        t = lock["tau_pix"]
        rows = []
        pred = predict(tag, selected(tag), im, co, alarm)
        for i, s in enumerate(seq):
            g = gt(s)
            a = int(g.sum())
            flag = bool(alarm[i])
            prob = restored(pred[i], im.box[i]).cpu().numpy()
            assert np.isfinite(prob).all()
            y = (prob > t) & flag
            b = int(y.sum())
            tp = int((g & y).sum())
            rows.append(
                dict(
                    id=s.name,
                    alarm=flag,
                    score=float(scores[i]),
                    small=bool(a and a / g.size <= cut),
                    gt=a,
                    pred=b,
                    tp=tp,
                    fp=b - tp,
                    dice=2 * tp / (a + b) if a else None,
                    ape_pct=100 * abs(b - a) / a if a else None,
                )
            )
        table(out / tag / "per_image.csv", rows)
        row = dict(
            tag=tag,
            upstream=u,
            refiner=names[tag],
            epoch=lock["epoch"],
            tau_img=c["tau"],
            tau_pix=t,
            **metrics(rows),
        )
        summ.append(row)
        print(
            "Evaluation", tag, "Dice", row["dice"], "conditional", row["conditional"], flush=True
        )
    assert len({(x["normal_alarm"], x["alarmed"]) for x in summ}) == 1
    return summ


@torch.no_grad()
def timing(u):
    # Batch 1, FP32, GPU-resident normalized input through original-resolution mask, includes CPU transfers in PC.
    path = out / u / "timing.json"
    if path.exists():
        return get(path)
    n = detector(u)
    im = Images(sets["dev"])
    c = get(out / u / "cal.json")
    rows = []
    tags = plans[u][:3]
    base = None
    for turn in range(1 if smoke else 3):
        for tag in tags[turn:] + tags[:turn]:
            net = selected(tag)
            t = get(out / tag / "lock.json")["tau_pix"]

            def one(i):
                x, v = im.batch(slice(i, i + 1))
                m, s = raw(u, n, x, v)
                flag = float(s[0]) > c["tau"]
                if flag:
                    m = norm(u, m, c)
                    if net is not None:
                        m = logits(tag, net, x, m).softmax(1)[:, 1]
                    mask = restored(m[0], im.box[i]) > t
                else:
                    mask = torch.zeros(im.box[i][-2:], device=D, dtype=torch.bool)
                return flag

            for i in range(min(8, len(im.seq))):
                one(i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            flags = [one(i) for i in range(len(im.seq))]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if base is None:
                base = flags
            assert base == flags, "Inconsistent alarms at batch=1"
            rows.append(
                dict(
                    tag=tag,
                    run=turn + 1,
                    dev_n=len(flags),
                    alarms=sum(flags),
                    ms_img=dt * 1000 / len(flags),
                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                )
            )
            print("Timing", rows[-1], flush=True)
            del net
    js(path, rows)
    return rows


def run(data_dir, run_dir, quick=False, source="ksdd2", index=0):
    global dataset, fold, H, W
    dataset, fold = source, index
    H, W = (256, 256) if quick else splits.CANVAS[dataset]
    supervised.CANVAS_WH = (W, H)
    global sets, mu, sd, data, out, smoke, E, R
    data, out, smoke = data_dir, run_dir, quick
    E, R = (2, 2) if smoke else (300, 30)
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sets = split()
    seed()
    mu = torch.tensor(IMAGENET_MEAN, device=D)[None, :, None, None]
    sd = torch.tensor(IMAGENET_STD, device=D)[None, :, None, None]
    env = dict(
        torch=str(torch.__version__),
        vision=str(torchvision.__version__),
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        numpy=np.__version__,
        cuda=torch.version.cuda,
    )
    print(env, "SMOKE" if smoke else "FULL", out, flush=True)
    js(out / f"env_{time.time_ns()}.json", env)
    protocol = dict(
        smoke=smoke,
        seed=43,
        dataset=dataset,
        fold=fold if dataset == "ksdd1" else None,
        split_hash=digest(splits.manifest(dataset, fold)),
        grid=grid,
        canvas=[H, W],
        SSN_epochs=E,
        refiner_epochs=R,
        plans=plans,
        names=names,
        pc_normal_folds=blocks(),
        train_names=[s.name for s in sets["train"]],
        dev_names=[s.name for s in sets["dev"]],
        code={
            p.relative_to(root.parent).as_posix(): digest(p)
            for folder in [root, root.parent / "models"]
            for p in folder.rglob("*.py")
        },
    )
    if (out / "protocol.json").exists():
        assert (
            get(out / "protocol.json") == protocol
        ), "Changed code or data. Use a new output directory."
    else:
        js(out / "protocol.json", protocol)
    if (out / "DONE.json").exists() and valid_summary():
        print("Already finished")
        return
    ratios = []
    for k, seq in sets.items():
        for s in seq:
            g = gt(s)
            if k == "train" and s.is_positive:
                ratios.append(g.mean())
    cut = float(np.quantile(ratios, 0.25))
    print("small area cutoff", cut, flush=True)
    train_ssn()
    free()
    train_group("SSN")
    free()
    bank()
    free()
    train_group("PC")
    free()
    assert all(trained(t) for t in names)
    locks = {t: get(out / t / "lock.json") for t in names}
    locks.update({u: get(out / u / "cal.json") for u in plans})
    locks["small_cut"] = cut
    lockfile = out / "LOCK_BEFORE_TEST.json"
    if lockfile.exists():
        assert get(lockfile) == locks
    else:
        js(lockfile, locks)
    print("All 8 operating points locked", flush=True)
    seq = samples_test()
    results = []
    for u in plans:
        results += evaluate(u, seq, cut)
        free()
    results.sort(key=lambda x: x["tag"])
    table(out / "summary.csv", results)
    js(out / "summary.json", results)
    times = []
    for u in plans:
        times += timing(u)
        free()
    table(out / "latency_dev.csv", times)
    assert valid_summary()
    js(out / "DONE.json", dict(smoke=smoke, groups=8, n=len(seq)))


def valid_summary():
    return (
        all(
            (out / p).exists()
            for p in ["summary.csv", "summary.json", "latency_dev.csv"]
            + [f"{t}/per_image.csv" for t in names]
        )
        and len(get(out / "summary.json")) == 8
    )
