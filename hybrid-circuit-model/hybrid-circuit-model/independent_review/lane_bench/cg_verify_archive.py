"""File checks only. No model construction, numerical inference or training."""
import argparse
import json
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TALK_DATA", Path.home() / "Documents" / "data")) / "chatgpt-v1"
OUT = HERE / "results" / "cg_archive" / "summary.json"


def require(test, detail):
    if not test:
        raise ValueError(detail)


def load(root, filename, arm, seed, recipe=None):
    path = root / filename
    require(path.is_file() and not path.is_symlink(), filename)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(arm=arm, seed=seed)
    if recipe is not None:
        expected.update(recipe=recipe)
    model = obj.pop("model")
    require(obj == expected and len(model) > 0, (filename, "metadata"))
    for k, v in model.items():
        require(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item(), (filename, k))
    return model


def differences(base, other):
    require(set(base) == set(other), "unexpected keys")
    for name, t in base.items():
        v = other[name]
        require(v.shape == t.shape and v.dtype == t.dtype, (name, "schema mismatch"))
    return sum(not torch.equal(t, other[name]) for name, t in base.items())


def base_of(revision):
    return {k[5:]: v for k, v in revision.items() if k.startswith("base.")}


def one_group(root, arm, seed, partial):
    fresh = load(root, f"cf1_{arm}_fresh_s{seed}.pt", arm, seed, "fresh")
    fixed = load(root, f"cf1_{arm}_fixed_s{seed}.pt", arm, seed, "fixed")
    require(differences(fresh, fixed) > 0, "fixed and fresh weights coincide")
    rev = load(root, f"cf1r_{arm}_s{seed}.pt", arm, seed)
    require(differences(fresh, base_of(rev)) == 0, "revision changed the base")
    extra = {k: t for k, t in rev.items() if not k.startswith("base.")}
    require(set(extra) == {"code", "onset", "alphabet", "boundary.weight", "boundary.bias"}, "revision keys")
    vocab = len(extra["alphabet"])
    require(extra["code"].shape == (vocab, 32) and extra["onset"].shape == (9, 5, vocab), "code or onset")
    require(extra["alphabet"].shape == (vocab,) and extra["alphabet"].dtype == torch.bool, "letters")
    w, bias = extra["boundary.weight"], extra["boundary.bias"]
    require(w.ndim == 2 and w.shape[0] == 18 and w.shape[1] > 24 * vocab and bias.shape == (18,), "gate")
    nights = []
    for owner in range(4):
        filename = f"cf2_{arm}_s{seed}_o{owner}_one.pt"
        if partial and not (root / filename).exists():
            continue
        post = load(root, filename, arm, seed)
        require(differences(fresh, post) > 0, (filename, "no change"))
        require(all(differences(prev, post) > 0 for prev in nights), "duplicate owners")
        nights.append(post)
    return dict(arm=arm, seed=seed, files=3 + len(nights), exact_base_tensors=len(fresh),
                extra_gate_parameters=w.numel() + bias.numel(), distinct_first_nights=len(nights))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="folder containing the saved snapshots")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--available", action="store_true", help="allow pending night-one files, no report")
    mode.add_argument("--record", action="store_true", help="write a new public counts-only summary")
    args = ap.parse_args()
    torch.set_num_threads(1)
    groups = [one_group(args.root, a, s, args.available) for a in ("M", "H") for s in (1, 2, 3)]
    for rec in groups:
        print(rec)
    count = sum(r["files"] for r in groups)
    summary = dict(total=count, groups=groups)
    if args.available:
        print(f"Partial check of {count} files. No final verdict.")
        return
    require(count == 42, "missing snapshots")
    if args.record:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    if OUT.exists():
        require(json.loads(OUT.read_text(encoding="utf-8")) == summary, "archive report differs")
    print("42 snapshots checked. All six revised models have exactly matching frozen base tensors.")


if __name__ == "__main__":
    main()
