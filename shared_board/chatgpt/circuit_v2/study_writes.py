"""Coalesce checkpoint writes without changing serialization or destinations.

The training modules still select and validate all tensors, paths, steps and
hashes. The data sink never skips flush or fsync. Existing partials are an
error. Keep the buffer bounded even for a single large serialized tensor.
"""
from pathlib import Path
import gc
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_volumes import split

CHUNK = 8 << 20


class Sequential:
    def __init__(self, f):
        self.stream = f
        self.block = bytearray()

    def flush(self):
        if self.block:
            assert self.stream.write(self.block) == len(self.block)
            self.block.clear()
        self.stream.flush()

    def write(self, b):
        view = memoryview(b).cast("B")
        total = len(view)
        while view:
            n = min(len(view), CHUNK - len(self.block))
            self.block.extend(view[:n])
            if len(self.block) == CHUNK:
                assert self.stream.write(self.block) == CHUNK
                self.block.clear()
            view = view[n:]
        return total


def install(t, home):
    old = t.safe
    def safe(path, produce):
        if path.suffix != ".pt":
            return old(path, produce)
        assert path.resolve().is_relative_to(home.resolve())
        assert not path.exists()
        start = time.monotonic()
        tmp = path.with_suffix(path.suffix + ".writing")
        with tmp.open("xb", buffering=0) as stream:
            receiver = Sequential(stream)
            produce(receiver)
            receiver.flush()
            os.fsync(stream.fileno())
        assert not path.exists()
        tmp.rename(path)
        result = t.w.digest(path)
        print("storage", path.name, path.stat().st_size, round(time.monotonic()-start, 3), result, flush=True)
        return result
    t.safe = safe

    def numeric(path, net):
        import numpy as np
        assert path.resolve().is_relative_to(home.resolve())
        assert path.suffix == ".partial"
        start = time.monotonic()
        with path.open("xb", buffering=0) as f:
            dest = Sequential(f)
            for v in net.parameters():
                x = v.detach().cpu().numpy()
                assert x.dtype == np.float32 and np.isfinite(x).all()
                dest.write(x.astype("<f4", copy=False).tobytes())
            dest.flush()
            os.fsync(f.fileno())
        mark = t.w.digest(path)
        assert mark == t.w.flat(net)
        print("flat", path.stat().st_size, round(time.monotonic()-start, 3), mark, flush=True)
        return mark
    t.w.dump_flat = numeric


def check():
    from io import BytesIO
    import torch
    v = {"t": [torch.arange(k, dtype=torch.float32) for k in (16, 33, 0, 2999999, 1540000)]}
    v["2"] = v["t"][:1]
    a, b = BytesIO(), BytesIO()
    torch.save(v, a)
    out = Sequential(b)
    torch.save(v, out)
    out.flush()
    assert a.getvalue() == b.getvalue()
    b.seek(0)
    twice = torch.load(b, map_location="cpu", weights_only=True)
    assert all(torch.equal(s, t) for s, t in zip(twice["t"], v["t"], strict=True))
    assert twice["t"][0] is twice["2"][0]
    print("same bytes", len(a.getvalue()))


def run(original, trial, study, phase, jobs):
    assert phase in ("pre", "fit") and jobs
    if study == "calicor":
        import calicor_train as m
    elif study == "calico":
        import calico_train as m
    else:
        raise ValueError(study)
    root = split(original, trial)
    install(m.t, trial)
    for v in jobs:
        seed, name = v.split("/")
        m.learn(root, int(seed), name, phase)
        gc.collect()
        m.torch.cuda.empty_cache()


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:] == ["check"]:
        check()
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:])
