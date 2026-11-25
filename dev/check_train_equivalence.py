"""Training-path equivalence of firepfn with the research code on one batch (not part of the release).

    python dev/check_train_equivalence.py new BATCH.pt OUT_new.pt   # makes BATCH.pt from the prior
    python dev/check_train_equivalence.py old BATCH.pt OUT_old.pt   # research code on that batch
    python dev/check_train_equivalence.py compare OUT_old.pt OUT_new.pt

Model: the stage-1 (124) final checkpoint, train mode, bf16 autocast. Compares logits, the
cross-entropy loss, the S-norm penalty and the per-group gradient norms after backward.
"""
import os
import re
import sys

import torch
import torch.nn.functional as F

CKPT = os.environ.get("FIREPFN_EQ_TRAIN_CKPT",
                      "/bigwork/nhwpmawe/hydrapfn/hydrapfn/trained_models/hydrapfn7_124_kumo_large_last_known_good.cpkt")
_RE = re.compile(r"\.mixer\.(ssm|attn|deltanet)\.")


def make_batch(path):
    from firepfn.train.configs import STAGE1
    from firepfn.train.prior import build_prior_dataset, to_micro_batch
    from firepfn.train._tabicl_dataset import sample_group_hp
    torch.manual_seed(0)
    import numpy as np
    np.random.seed(0)
    cfg = dict(STAGE1, batch_size=8, tabicl_max_features=60)
    ds = build_prior_dataset(cfg)
    hp = sample_group_hp(ds.prior)
    hp["seq_len"], hp["train_size"] = 1024, 600
    x, y, n = to_micro_batch(ds.get_batch(8, forced_group_hp=hp), cfg["num_features"])
    torch.save({"x": x, "y": y, "n": n}, path)
    print(f"batch x {tuple(x.shape)}, classes/table {[int(y[:, b].max()) + 1 for b in range(y.shape[1])]}")


def s_norm_penalty(model, mult=3.0):
    s = [m._last_s_norm for m in model.modules() if getattr(m, "_last_s_norm", None) is not None]
    threshold = torch.stack([v.detach() for v in s]).median() * mult
    return torch.stack([torch.relu(v / threshold - 1.0) ** 2 for v in s]).mean()


def run(side, batch_path, out):
    b = torch.load(batch_path)
    x, y, n = b["x"].cuda(), b["y"].cuda(), b["n"]
    if side == "old":
        from hydrapfn.training.model_loader import load_model
        model, _, _ = load_model(CKPT, device="cuda", restore_optimizer=False)
        fwd = lambda: model((None, x, y), single_eval_pos=n)[0]   # noqa: E731
    else:
        from firepfn.loading import _read
        from firepfn.model import FirePFN
        cfg, state, _ = _read(CKPT)
        model = FirePFN.from_config(cfg)
        model.load_state_dict(state, strict=True)
        model.cuda()
        fwd = lambda: model(x, y, n)   # noqa: E731
    model.train()
    torch.manual_seed(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = fwd()
        t = y[n:].long()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t.flatten(), reduction="none",
                             label_smoothing=0.01).view(t.shape).mean(0).mean()
        pen = s_norm_penalty(model)
        loss = ce + 0.01 * pen
    loss.backward()
    groups = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            m = _RE.search(name)
            groups.setdefault(m.group(1) if m else "trunk", []).append(p.grad.float().norm() ** 2)
    norms = {g: float(torch.stack(v).sum().sqrt()) for g, v in groups.items()}
    torch.save({"logits": logits.float().cpu(), "ce": float(ce), "pen": float(pen), "norms": norms}, out)
    print(f"[{side}] ce {float(ce):.6f} pen {float(pen):.6f} grad norms {norms}")


def compare(a, b):
    A, B = torch.load(a), torch.load(b)
    ok = True
    d = float((A["logits"] - B["logits"]).abs().max())
    print(f"logits max|d| {d:.3e}")
    for k in ("ce", "pen"):
        rel = abs(A[k] - B[k]) / max(abs(A[k]), 1e-12)
        print(f"{k}: old {A[k]:.6f} new {B[k]:.6f} rel {rel:.2e}")
        ok &= rel < 1e-3
    for g in sorted(set(A["norms"]) | set(B["norms"])):
        va, vb = A["norms"].get(g, float("nan")), B["norms"].get(g, float("nan"))
        rel = abs(va - vb) / max(abs(va), 1e-12)
        print(f"grad norm {g}: old {va:.6f} new {vb:.6f} rel {rel:.2e}")
        ok &= rel < 1e-2
    print("TRAIN EQUIVALENCE", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    if sys.argv[1] == "new" and not os.path.exists(sys.argv[2]):
        make_batch(sys.argv[2])
    run(sys.argv[1], sys.argv[2], sys.argv[3])
