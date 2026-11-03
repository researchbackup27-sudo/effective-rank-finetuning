"""Reference implementation of "Raising Effective Rank Does Not Reliably Improve Fine-Tuned Image Classifiers:
A Controlled Study"."""

import copy
import math
import random

import numpy as np
import scipy.stats as sp_stats
import torch
import torch.nn as nn
import torch.nn.functional as F

SPLITS = (42, 99, 2026, 7, 123)
TRAIN_RATIO, VAL_RATIO, CUB_VAL_RATIO = 0.70, 0.15, 0.15
IMG_SIZE, BATCH_SIZE = 224, 32
HEAD_EPOCHS, MAX_EPOCHS, PATIENCE = 5, 45, 10
LR_HEAD, LR_FINETUNE, WEIGHT_DECAY, COSINE_ETA_MIN = 1e-3, 1e-4, 1e-4, 1e-6
STRENGTHS, PRESERVE_STRENGTH, RUNNING_MEAN = (0.005, 0.015, 0.05, 0.15), 0.05, 0.95
EIG_FLOOR = 1e-7
BACKBONES = {"convnext": "convnext_tiny.in12k_ft_in1k", "deit": "deit_small_patch16_224.fb_in1k"}
CORRUPTIONS = {
    "gaussian_noise": (0.04, 0.08, 0.12), "gaussian_blur": (1.0, 2.0, 3.0), "contrast": (0.6, 0.4, 0.2),
    "brightness": (1.3, 1.6, 2.0), "jpeg": (30, 15, 7),
}
ECE_BINS, PROBE_LAMBDAS = 15, (1e-4, 1e-3, 1e-2)
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def stratified_split(labels, seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO):
    """Stratified train / validation / test split (GastroVision)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels)); labels = np.asarray(labels)
    trval, test = train_test_split(idx, test_size=1.0 - train_ratio - val_ratio, random_state=seed, stratify=labels)
    train, val = train_test_split(trval, test_size=val_ratio / (train_ratio + val_ratio), random_state=seed,
                                  stratify=labels[trval])
    return train, val, test


def cub_split(train_labels, seed, val_ratio=CUB_VAL_RATIO):
    """CUB-200: the official test split is kept; a stratified val_ratio of the official train split (random_state =
    seed) becomes the validation set."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(train_labels))
    return train_test_split(idx, test_size=val_ratio, random_state=seed, stratify=np.asarray(train_labels))


def train_transform():
    from torchvision import transforms
    return transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                               transforms.ColorJitter(0.2, 0.2, 0.2, 0.1), transforms.ToTensor(),
                               transforms.Normalize(_MEAN, _STD)])


def eval_transform():
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(IMG_SIZE), transforms.ToTensor(),
                               transforms.Normalize(_MEAN, _STD)])


def class_balanced_sampler(labels):
    """WeightedRandomSampler with per-image weight 1 / (class count), drawn with replacement, one epoch =
    len(labels) draws."""
    from torch.utils.data import WeightedRandomSampler
    labels = np.asarray(labels); w = 1.0 / (np.bincount(labels) + 1e-6)
    return WeightedRandomSampler(w[labels].tolist(), len(labels), replacement=True)


def build_model(name, n_classes, pretrained=True):
    """timm backbone with a new linear classifier."""
    import timm
    tag = BACKBONES.get(name, name)
    return timm.create_model(tag, pretrained=pretrained, num_classes=n_classes, drop_path_rate=0.0)


def prelogit_features(model, x):
    """Standard pre-logit features: exactly the input of the classifier (pooling and, for ConvNeXt, the head
    normalisation included)."""
    return model.forward_head(model.forward_features(x), pre_logits=True)


def classifier(model):
    lin = model.get_classifier()
    if not isinstance(lin, nn.Linear):
        raise TypeError(f"expected a linear classifier, got {type(lin).__name__}")
    return lin


def effective_rank(features):
    """Exponential of the entropy of the normalised covariance eigenvalues of a feature matrix (N, D)."""
    f = torch.as_tensor(np.asarray(features)).double(); c = f - f.mean(0, keepdim=True)
    return _entropy_rank(torch.linalg.eigvalsh(c.T @ c).clamp(min=0))


def _entropy_rank(ev):
    p = ev / ev.sum().clamp(min=1e-30)
    return float(torch.exp(-(p * torch.log(p + 1e-30)).sum()))


def batch_rank(features):
    """Differentiable effective rank of a batch (B, D). For B < D the eigenvalues come from the B x B Gram matrix."""
    B, D = features.shape
    if B < 2:
        return features.new_tensor(1.0)
    f = features.double().cpu(); c = f - f.mean(0, keepdim=True)
    ev = torch.linalg.svdvals((c @ c.T if B < D else c.T @ c) / (B - 1))
    ev = torch.cat([ev, ev.new_zeros(D - ev.numel())]).clamp(min=EIG_FLOOR); p = ev / ev.sum()
    return torch.exp(-(p * torch.log(p)).sum()).float().to(features.device)


def rank_penalty(kind, alpha, rank, r0=None, running=None):
    """"increase": -alpha * rank. "preserve": alpha * (r0 - rank) while the running mean is below r0, else 0."""
    if kind == "increase":
        return -alpha * rank
    if kind == "preserve":
        return alpha * (r0 - rank) if running < r0 else 0.0 * rank
    raise ValueError(f"unknown penalty: {kind}")


def class_scatter(features, labels):
    """Trace and effective rank of the total, within-class and between-class scatter."""
    X = torch.as_tensor(np.asarray(features)).double(); c = X - X.mean(0, keepdim=True)
    _, idx = torch.unique(torch.as_tensor(np.asarray(labels)), return_inverse=True)
    oh = F.one_hot(idx).double(); between = oh @ ((oh.T @ c) / oh.sum(0)[:, None])
    out = {}
    for name, m in (("total", c), ("within", c - between), ("between", between)):
        ev = torch.linalg.eigvalsh(m.T @ m / len(X)).clamp(min=0)
        out[f"trace_{name}"], out[f"rank_{name}"] = float(ev.sum()), _entropy_rank(ev)
    out["within_over_between"] = out["trace_within"] / max(out["trace_between"], 1e-30)
    return out


def linear_cka(X, Y):
    """Linear centred kernel alignment between two feature matrices of the same images."""
    X, Y = np.asarray(X, float), np.asarray(Y, float); X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(s):
    torch.set_rng_state(s["torch"]); np.random.set_state(s["numpy"]); random.setstate(s["python"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    """Logits, labels, pre-logit features and mean cross-entropy over a loader."""
    model.eval(); L, Y, X, tot = [], [], [], 0.0
    for x, y in loader:
        f = prelogit_features(model, x.to(device)); out = classifier(model)(f)
        tot += float(F.cross_entropy(out, y.to(device))); L.append(out.float().cpu()); Y.append(y); X.append(f.float().cpu())
    return {"logits": torch.cat(L).numpy(), "labels": torch.cat(Y).numpy(), "features": torch.cat(X).numpy(), "loss": tot / len(L)}


def train_head(model, train_loader, epochs=HEAD_EPOCHS, device="cpu"):
    """Phase 1: train the classifier alone. Returns the shared starting state, with the mean batch rank r0."""
    model.to(device); head = {id(p) for p in classifier(model).parameters()}
    for p in model.parameters():
        p.requires_grad = id(p) in head
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            opt.zero_grad(); F.cross_entropy(model(x.to(device)), y.to(device)).backward(); opt.step()
    state = {"model": copy.deepcopy(model.state_dict()), "rng": rng_state()}
    model.train()
    with torch.no_grad():
        state["r0"] = float(np.mean([float(batch_rank(prelogit_features(model, x.to(device)))) for x, _ in train_loader]))
    return state


def fine_tune(model, start, train_loader, val_loader, kind="plain", alpha=0.0, max_epochs=MAX_EPOCHS, patience=PATIENCE, device="cpu"):
    """Phase 2 from a shared starting state: "plain", "increase" or "preserve". Returns the model at the lowest
    validation loss and one record per epoch. The model is modified in place: evaluate or copy it before the next call."""
    if kind not in ("plain", "increase", "preserve"):
        raise ValueError(f"unknown version: {kind}")
    if (getattr(train_loader, "persistent_workers", False) or getattr(train_loader, "generator", None) is not None
            or getattr(getattr(train_loader, "sampler", None), "generator", None) is not None):
        raise ValueError("matched batches need the global random state: no persistent_workers and no own generator")
    model.to(device); model.load_state_dict(start["model"]); set_rng_state(start["rng"])
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=COSINE_ETA_MIN)
    r0 = running = start["r0"]; best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        model.train(); ranks, active = [], 0
        for x, y in train_loader:
            opt.zero_grad(); f = prelogit_features(model, x.to(device)); loss = F.cross_entropy(classifier(model)(f), y.to(device))
            rank = batch_rank(f if kind != "plain" else f.detach())
            running = RUNNING_MEAN * running + (1 - RUNNING_MEAN) * float(rank.detach())
            if kind != "plain":
                loss = loss + rank_penalty(kind, alpha, rank, r0, running)
            loss.backward(); opt.step()
            ranks.append(float(rank.detach())); active += kind == "increase" or (kind == "preserve" and running < r0)
        sched.step(); ev = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "val_loss": ev["loss"], "val_acc": float((ev["logits"].argmax(1) == ev["labels"]).mean()),
                        "effective_rank": effective_rank(ev["features"]), "batch_rank": float(np.mean(ranks)), "penalty_on": active / len(ranks)})
        if ev["loss"] < best:
            best, wait, best_state = ev["loss"], 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def corrupt(images, name, severity, noise_seeds=None):
    """Apply one corruption at severity 1, 2 or 3 to uint8 images (N, H, W, 3) already resized and centre-cropped.
    Output in [0, 1], before normalisation. noise_seeds: one integer per image, unique per image and severity."""
    if severity not in (1, 2, 3):
        raise ValueError(f"severity must be 1, 2 or 3, got {severity}")
    from torchvision.io import decode_jpeg, encode_jpeg
    import torchvision.transforms.functional as TF
    level = CORRUPTIONS[name][severity - 1]
    u8 = torch.as_tensor(np.asarray(images, np.uint8)).permute(0, 3, 1, 2).contiguous()
    if name == "jpeg":
        return torch.stack([decode_jpeg(encode_jpeg(im, quality=int(level))) for im in u8]).float() / 255
    x = u8.float() / 255
    if name == "gaussian_noise":
        seeds = noise_seeds if noise_seeds is not None else range(len(x))
        nz = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(int(s))) for s in seeds])
        return (x + level * nz).clamp(0, 1)
    if name == "gaussian_blur":
        k = 2 * math.ceil(3 * level) + 1
        return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[level, level])
    if name == "contrast":
        return TF.adjust_contrast(x, level)
    if name == "brightness":
        return TF.adjust_brightness(x, level)
    raise ValueError(name)


def robustness(clean_acc, corrupted_accs):
    """mCA = mean accuracy over the 15 corrupted conditions; rCA = mCA / clean accuracy."""
    mca = float(np.mean(corrupted_accs))
    return {"mCA": mca, "rCA": mca / clean_acc if clean_acc > 0 else float("nan")}


def _softmax(z):
    z = np.asarray(z, float); z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(logits, labels, bins=ECE_BINS):
    """Expected calibration error with `bins` equal-width confidence bins, (lo, hi]."""
    p = _softmax(logits); conf, pred = p.max(1), p.argmax(1); cor = (pred == np.asarray(labels)).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(cor[m].mean() - conf[m].mean())
    return float(e)


def nll(logits, labels):
    """Mean negative log-likelihood."""
    p = _softmax(logits); return float(-np.mean(np.log(p[np.arange(len(labels)), np.asarray(labels)] + 1e-12)))


def macro_f1(logits, labels):
    from sklearn.metrics import f1_score
    return float(f1_score(np.asarray(labels), np.asarray(logits).argmax(1), average="macro", zero_division=0))


def linear_probe(X_train, y_train, X_val, y_val, X_test, y_test, n_classes, lambdas=PROBE_LAMBDAS):
    """Transfer of frozen features: features standardised with the training mean and SD, multinomial logistic
    regression with an L2 penalty lambda * ||W||^2 fitted by L-BFGS for each lambda; the lambda with the best
    validation accuracy is kept (ties go to the larger lambda)."""
    Xtr, Xva, Xte = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (X_train, X_val, X_test))
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    yt = torch.as_tensor(np.asarray(y_train)).long(); best = None
    for lam in lambdas:
        W = torch.zeros(Xtr.shape[1], n_classes, requires_grad=True); b = torch.zeros(n_classes, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-7, tolerance_change=1e-10)
        def closure():
            opt.zero_grad(); loss = F.cross_entropy(Xtr @ W + b, yt) + lam * (W ** 2).sum(); loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad():
            va = float(((Xva @ W + b).argmax(1).numpy() == np.asarray(y_val)).mean())
            te = float(((Xte @ W + b).argmax(1).numpy() == np.asarray(y_test)).mean())
        if best is None or va > best[0] or (va == best[0] and lam > best[1]):
            best = (va, lam, te)
    return best[2], best[1]


def wilcoxon_exact(d):
    """Two-sided exact Wilcoxon signed-rank test with midranks, by dynamic programming (zeros dropped)."""
    nz = np.asarray(d, float); nz = nz[np.abs(nz) >= 1e-12]
    if not len(nz):
        return 1.0
    r = np.rint(2 * sp_stats.rankdata(np.abs(np.round(nz, 12)))).astype(int); c = np.zeros(r.sum() + 1); c[0] = 1.0
    for x in r:
        c[x:] = c[x:] + c[:len(c) - x].copy()
    mu = r.sum() / 2; obs = abs(r[nz > 0].sum() - mu)
    return float(c[np.abs(np.arange(len(c)) - mu) >= obs - 1e-9].sum() / c.sum())


def signflip_test(d, n_random=200000, seed=1):
    """Two-sided sign-flip test of the mean: exact up to n = 16, random sign flips above."""
    d = np.asarray(d, float); n = len(d)
    if n <= 16:
        S = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        return float((np.abs(S @ d / n) >= abs(d.mean()) - 1e-12).mean())
    S = np.random.default_rng(seed).integers(0, 2, (n_random, n)) * 2 - 1
    return float(((np.abs(S @ d / n) >= abs(d.mean()) - 1e-12).sum() + 1) / (n_random + 1))


def strength_slopes(outcomes):
    """Slope of an outcome over the ordered strengths, one per matched set. `outcomes`: (sets, strengths)."""
    y = np.asarray(outcomes, float)
    return np.array([np.polyfit(np.arange(y.shape[1]), row, 1)[0] for row in y])


def holm(pvalues):
    """Holm step-down adjustment over the finite p-values; NaN stays NaN."""
    ps = np.asarray(pvalues, float); adj = np.full(len(ps), np.nan); fin = np.where(np.isfinite(ps))[0]; run = 0.0
    for rank, i in enumerate(fin[np.argsort(ps[fin])]):
        run = max(run, min(1.0, (len(fin) - rank) * ps[i])); adj[i] = run
    return adj
