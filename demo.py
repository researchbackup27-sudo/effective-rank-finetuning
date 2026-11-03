"""Runs the study design on synthetic images with a small CNN, then checks the implementation. CPU only."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import effective_rank as er

N_CLASSES, SIZE = 6, 32


class TinyNet(nn.Module):
    """Small CNN with the timm interface used by the reference functions."""
    def __init__(self, n_classes=N_CLASSES, width=32):
        super().__init__()
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.stages = nn.Sequential(block(3, width), block(width, width), block(width, 2 * width)); self.fc = nn.Linear(2 * width, n_classes)

    def forward_features(self, x):
        return self.stages(x)

    def forward_head(self, x, pre_logits=False):
        x = x.mean(dim=(2, 3)); return x if pre_logits else self.fc(x)

    def get_classifier(self):
        return self.fc

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def make_images(seed, n_per_class=90):
    rng = np.random.RandomState(seed); X, y = [], []
    for c in range(N_CLASSES):
        t = np.kron(rng.randn(4, 4, 3), np.ones((SIZE // 4, SIZE // 4, 1)))
        for _ in range(n_per_class):
            X.append(np.clip(127.5 + 40 * (t + 0.9 * rng.randn(SIZE, SIZE, 3) + 0.5 * rng.randn(1, 1, 3)), 0, 255).astype(np.uint8)); y.append(c)
    return np.stack(X), np.array(y)


def loaders(X, y, parts):
    ds = [TensorDataset((torch.as_tensor(X[i]).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.25, torch.as_tensor(y[i])) for i in parts]
    return (DataLoader(ds[0], batch_size=er.BATCH_SIZE, sampler=er.class_balanced_sampler(y[parts[0]]), drop_last=True),
            DataLoader(ds[1], batch_size=64), DataLoader(ds[2], batch_size=64))


def matched_set(seed):
    """One matched set: all versions start from the same state and see the same batches."""
    X, y = make_images(100); parts = er.stratified_split(y, seed); Xt, yt = make_images(200); tp = er.stratified_split(yt, 0)
    target = loaders(Xt, yt, tp); er.set_seed(seed); train, val, test = loaders(X, y, parts)
    model = TinyNet(); start = er.train_head(model, train, epochs=1); start_features = er.evaluate(model, test)["features"]; rows = {}
    versions = [("plain", "plain", 0.0)] + [(f"increase {a}", "increase", a) for a in er.STRENGTHS] + [("preserve", "preserve", er.PRESERVE_STRENGTH)]
    for name, kind, alpha in versions:
        model, hist = er.fine_tune(model, start, train, val, kind, alpha, max_epochs=4, patience=2)
        ev = er.evaluate(model, test); P = [er.evaluate(model, l) for l in target]
        acc = float((ev["logits"].argmax(1) == ev["labels"]).mean())
        transfer, _ = er.linear_probe(*(z for p in P for z in (p["features"], p["labels"])), N_CLASSES)
        rows[name] = {"acc": acc, "transfer": transfer, "rank": er.effective_rank(ev["features"]), "cka": er.linear_cka(ev["features"], start_features),
                      "w/b": er.class_scatter(ev["features"], ev["labels"])["within_over_between"], "ece": er.ece(ev["logits"], ev["labels"]),
                      "nll": er.nll(ev["logits"], ev["labels"]), "f1": er.macro_f1(ev["logits"], ev["labels"]), "on": float(np.mean([h["penalty_on"] for h in hist]))}
    return rows


def check_matching():
    """Every version of a matched set receives identical batches."""
    X, y = make_images(100, 40); parts = er.stratified_split(y, 42); er.set_seed(42); train, val, _ = loaders(X, y, parts)
    model = TinyNet(); start = er.train_head(model, train, epochs=1); seen = []

    class Recorder:
        def __init__(self, loader, log):
            self.loader, self.log = loader, log

        def __iter__(self):
            for x, t in self.loader:
                self.log.append((float(x.sum()), t.tolist())); yield x, t

    for kind, alpha in (("plain", 0.0), ("increase", 0.15), ("preserve", 0.05)):
        seen.append([]); er.fine_tune(model, start, Recorder(train, seen[-1]), val, kind, alpha, max_epochs=2)
    assert seen[0] == seen[1] == seen[2] and len(seen[0]) > 0


def checks():
    torch.manual_seed(0); f = torch.randn(32, 200, dtype=torch.float64, requires_grad=True)
    c = f - f.mean(0); ev = torch.linalg.svdvals(c.T @ c / 31).clamp(min=er.EIG_FLOOR); p = ev / ev.sum(); full = torch.exp(-(p * p.log()).sum())
    g1, = torch.autograd.grad(full, f, retain_graph=True); r = er.batch_rank(f); g2, = torch.autograd.grad(r, f)
    assert abs(float(full.detach()) - float(r.detach())) < 1e-4 and float((g1 - g2).norm() / g1.norm()) < 1e-5
    inc, = torch.autograd.grad(er.rank_penalty("increase", 0.05, er.batch_rank(f)), f)
    on, = torch.autograd.grad(er.rank_penalty("preserve", 0.05, er.batch_rank(f), 20.0, 19.0), f)
    off, = torch.autograd.grad(er.rank_penalty("preserve", 0.05, er.batch_rank(f), 20.0, 21.0), f)
    assert torch.allclose(inc, on) and float(off.abs().max()) == 0
    X = np.random.default_rng(0).normal(size=(400, 30)); Q = np.linalg.qr(np.random.default_rng(1).normal(size=(30, 30)))[0]
    assert abs(er.linear_cka(X, 3 * X @ Q + 1) - 1) < 1e-9 and er.effective_rank(X) <= 30
    d = np.random.default_rng(2).normal(size=12)
    assert abs(er.wilcoxon_exact(d) - er.sp_stats.wilcoxon(d, method="exact").pvalue) < 1e-12
    for bad in (lambda: er.rank_penalty("other", 0.05, er.batch_rank(f)), lambda: er.corrupt(make_images(0, 1)[0], "contrast", 0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    u8 = make_images(0, 2)[0]
    assert all(er.corrupt(u8, n, s).shape == (len(u8), 3, SIZE, SIZE) for n in er.CORRUPTIONS for s in (1, 2, 3))


if __name__ == "__main__":
    sets = [matched_set(s) for s in (42, 99, 2026)]; keys = list(sets[0]["plain"])
    print(f"{'version':16s}" + "".join(f"{k:>10s}" for k in keys))
    for v in sets[0]:
        print(f"{v:16s}" + "".join(f"{np.mean([s[v][k] for s in sets]):10.3f}" for k in keys))
    order = ["plain"] + [f"increase {a}" for a in er.STRENGTHS]
    slopes = er.strength_slopes([[s[v]["transfer"] for v in order] for s in sets])
    print("transfer slopes per set:", np.round(slopes, 4), "sign-flip p:", er.signflip_test(slopes))
    checks(); check_matching(); print("implementation checks passed")
