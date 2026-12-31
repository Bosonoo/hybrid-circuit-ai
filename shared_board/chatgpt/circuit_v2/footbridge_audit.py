"""FOOTBRIDGE. Explain failed numerical checks on already attempted calibrations.

No intervention, model modification, alternative solver, exam, or raw
release. The registered implementation takes precedence. This independent
record locates the failed check and reports scalar conditioning only.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))

import footbridge as fb
from footbridge import m, ink, study
from inkrelay_run import history


def triggers(matrix, contact):
    import numpy as np
    z = matrix.astype(np.float64)
    other = np.delete(z, contact, axis=0)
    u = other.mean(axis=0)
    centered = other-u
    w = np.linalg.solve(centered.T@centered/len(other)+np.eye(z.shape[1])*.001,
                        z[contact]-u)
    diff = z[contact]-other
    n = 0
    ranges = []
    while True:
        margins = diff@w
        j = int(margins.argmin())
        if n in (0, 128, 512, 1024, 2048):
            ranges.append(float(margins[j]))
        if n == 2048 or margins[j] >= 1.:
            break
        den = diff[j]@diff[j]
        assert den > 0
        w += (1.-margins[j])*diff[j]/den
        n += 1
    span = float(margins[j])
    data = dict(initial_min=ranges[0], last_min=span, steps=n, path=ranges)
    if not span > 1.e-9:
        try:
            fb.teach.trigger(z, contact)
        except ValueError as exc:
            assert str(exc) == "unresolved input"
            return data
        raise AssertionError("unexpected separation")
    w *= 24./span
    b = 12.-z[contact]@w
    v, offset, loops, gap = fb.teach.trigger(z, contact)
    assert loops == n and np.array_equal(w.astype("<f4"), v) and offset == np.float32(b)
    return dict(data, peak_weight=float(abs(v).max()), peak_bias=float(abs(offset)), gap=gap)


def locate(front, states, drive, contact, labels):
    import numpy as np
    a = fb.teach
    assert all(np.isfinite(x).all() for x in (front, states, drive))
    x = states.astype(np.float64)
    selected = a.columns(x)
    gate = triggers(front, contact)
    result = []
    for mode in a.ARMS:
        line = dict(mode=mode)
        if "gap" not in gate:
            line.update(stage="trigger")
        else:
            delta = drive[labels].astype(np.float64)-drive[contact].astype(np.float64)
            R = 2.*x[:, selected]
            C, _, k, spectrum = np.linalg.lstsq(R, a.objective(delta, mode), rcond=1.e-10)
            assert k == a.TARGETS and spectrum[0]/spectrum[-1] < 1.e6
            peak = float(abs(C.astype("<f4")).max())
            assert np.isfinite(peak)
            line.update(rank=int(k), condition=float(spectrum[0]/spectrum[-1]),
                        peak_send=peak)
            limit = max(peak, gate["peak_bias"], gate["peak_weight"])
            if limit > 10000:
                line.update(stage="coefficient")
            else:
                line.update(stage="accepted")
        try:
            cols, values, meta = a.teach(front, states, drive, contact, labels, mode)
        except ValueError as exc:
            assert line["stage"] == "trigger" and str(exc) == "unresolved input"
        except AssertionError:
            assert line["stage"] == "coefficient"
        else:
            assert line["stage"] == "accepted" and cols == selected
            assert values.size == a.COUNT and meta["absolute"] == limit
            line.update(fingerprint=hashlib.sha256(values.tobytes()).hexdigest())
        result.append(line)
    return dict(gate=gate, checks=result)


def audit(src, out, seed):
    start = time.monotonic()
    assert seed in (1, 2, 3)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    _, reader = study.install(study.Input("named"))
    w, torch = reader.w, reader.torch

    def check():
        assert reader.guard(out) < 86 and time.monotonic()-start < 250
        assert torch.cuda.max_memory_allocated() <= 13*2**29
        assert min(shutil.disk_usage(p).free for p in (src, out)) >= 17*2**30

    check()
    main, trips, old = history(src, out, seed, "named", w.read, w.stamp)
    assert trips["code"] == reader.scripts()
    with torch.no_grad():
        import book_cell
        net, ref = reader.identify(src, out, seed, "after", study.dest(out, seed, "named"))
        assert ref == main["ref"] and old["writer"] == w.flat(net) == ref["whole"]
        _, mask, letters, _, _ = reader.make_views(src, seed)
        ids = reader.blue.b.encoder(src)
        contact, labels = fb.contrasts(ids)
        assert letters == fb.o.t.stations(ids)
        assert list(letters) == trips["alphabet"] and w.stamp(mask.tolist()) == trips["mask"]
        clock = reader.Clock(net, "cuda")
        assert clock.proof == main["layout"] == old["layout"]
        states, _, summary = ink.calibrate(clock, letters)
        assert summary == old["calibration"]
        drive = net.embedding.weight.detach()*math.sqrt(net.d)
        front = net.trace.contacts(book_cell.norm(drive)).float()
        check()
        record = locate(front.cpu().numpy(), states.cpu().numpy(), drive.cpu().numpy(),
                        contact, labels)
        for row in record["checks"]:
            folder = fb.path(out, seed, row["mode"])
            assert folder.is_dir()
            if row["stage"] == "accepted":
                assert w.digest(folder/"parts.f32") == row["fingerprint"]
                assert w.read(folder/"fit.json")["part"]["weights"] == row["fingerprint"]
            else:
                assert not (folder/"fit.json").exists() and not (folder/"parts.f32").exists()
        assert old["writer"] == w.flat(net)
    check()
    print(json.dumps(dict(seed=seed, parent=ref["whole"], **record),
                     sort_keys=True, allow_nan=False), flush=True)


def run(src, out):
    clock = time.monotonic()
    m.split(src, out)
    saved = {}
    for seed in (1, 2, 3, 3, 2, 1):
        assert time.monotonic()-clock < 1440
        cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
               str(src), str(out), str(seed)]
        raw = subprocess.check_output(cmd, input=m.inputs(out, seed, "combined"), timeout=260)
        data = json.loads(raw.splitlines()[-1])
        assert data["seed"] == seed and saved.setdefault(seed, data) == data
        print(json.dumps(data, sort_keys=True), flush=True)
    print("Independent calibration repeat", round(time.monotonic()-clock, 1))


if __name__ == "__main__":
    assert sys.flags.isolated and __debug__ and len(sys.argv) in (3, 4)
    x, y = map(Path, sys.argv[1:3])
    assert x == x.resolve() and y == y.resolve() == Path(os.environ["CIRCUIT_V2_HOME"])
    if len(sys.argv) == 3:
        run(x, y)
    else:
        audit(x, y, int(sys.argv[3]))
