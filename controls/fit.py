"""Auxiliary heads share the frozen supervised detector's maps and alarm decisions."""

import numpy as np
import torch
from torch.nn import functional as F
import run as e
from . import heads


def forward(name, net, x, c, valid):
    c = c[:, None]
    if name.startswith("PPAC"):
        return net(x, c, valid)
    if name == "PNI":
        return c + net(x, c.repeat(1, 3, 1, 1))
    if name in ("R1", "Unit"):
        return net(torch.cat([x, c], 1))
    return net(x, c)


@torch.no_grad()
def predict(name, net, im, coarse, alarm, paired=False):
    net.eval()
    result = torch.zeros_like(coarse)
    step = 2 if name == "PNI" or e.dataset == "ksdd1" else 8
    if paired:
        step = 8 if e.dataset == "mt" else 4
    ids = list(range(len(im.seq))) if paired else torch.where(alarm)[0].tolist()
    for j in range(0, len(ids), step):
        ix = ids[j : j + step]
        x, v = im.batch(ix)
        z = forward(name, net, x, coarse[ix], v)
        result[ix] = z[:, 0].clamp(0, 1) if name == "PNI" else z.softmax(1)[:, 1]
    return result


def train(name, seed, path, images, coarse, dev, maps, alarm, pni, paired=False):
    path.mkdir(exist_ok=True, parents=True)
    if (path / "lock.json").exists() and e.valid(path / "best.pt"):
        return
    e.seed(seed)
    net = heads.build(name, seed, pni).to(e.D)
    epochs = 2 if e.smoke else 30
    micro = 4 if name == "PNI" or e.dataset == "ksdd1" else 8
    scheduler = None
    if name == "PNI":
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    elif name == "PPAC_author":
        opt = torch.optim.Adam(net.optimizer_groups())
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ckpt = path / "resume.pt"
    history = []
    start = 1
    if e.valid(ckpt):
        state = e.load(ckpt)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"] + 1
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        del state
    weights = None if name == "PPAC_author" else torch.tensor([1.0, 5.0], device=e.D)
    for epoch in range(start, epochs + 1):
        net.train()
        order = np.random.default_rng(seed * 1009 + epoch).permutation(len(coarse))
        for j in range(0, len(order), 8):
            group = order[j : j + 8]
            idx = torch.as_tensor(group, device=e.D)
            labels = e.flip(images.y[idx // 4], images.box, group).long()
            denominator = (
                (labels != 255).sum()
                if weights is None
                else (labels == 0).sum() + 5 * (labels == 1).sum()
            )
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(group), micro):
                ii = idx[i : i + micro]
                x = e.flip(images.batch(ii // 4)[0], images.box, group[i : i + micro])
                y = labels[i : i + micro]
                z = forward(name, net, x, coarse[ii].float(), y != 255)
                if name == "PNI":
                    loss = (
                        heads.compute_pni_masked_loss(z, (y == 1)[:, None].float(), y != 255)[0]
                        * len(ii)
                        / len(group)
                    )
                else:
                    loss = (
                        F.cross_entropy(z, y, weight=weights, ignore_index=255, reduction="sum")
                        / denominator
                    )
                if not torch.isfinite(loss):
                    raise ArithmeticError(name)
                loss.backward()
            opt.step()
        if scheduler:
            scheduler.step()
        if epoch % 2 == 0 or e.smoke:
            history += e.sweep(epoch, dev, predict(name, net, dev, maps, alarm, paired=paired), alarm)
            if max(history, key=e.rank)["epoch"] == epoch:
                e.save(path / "best.pt", net.state_dict())
        e.save(
            ckpt,
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict() if scheduler else None,
                epoch=epoch,
                history=history,
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )
        print(name, seed, epoch, epochs, flush=True)
    e.table(path / "dev_grid.csv", history)
    e.js(path / "lock.json", max(history, key=e.rank))
