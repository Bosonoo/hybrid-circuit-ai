"""Storage option for CALICOR and TEMPER pre only, on the actual trial drive.

Use study_paced or temper for fit. The other process reads the full stored
step-100 file and checks the digest before torch.load or any resumed step.
Do not use for any training without the cold restart.
"""
from pathlib import Path
import hashlib, io, os, shutil, sys, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_paced as sp

ALLOWED = {"calicor": ("full", "slow"), "temper": ("attenuated", "corrected")}


class Ledger:
    def __init__(self, handle):
        self.handle = handle
        self.amount = 0
        self.mark = hashlib.sha256()

    def write(self, data):
        n = self.handle.write(data)
        if n != len(data):
            raise OSError("short write")
        self.mark.update(data)
        self.amount += n
        return n

    def flush(self):
        self.handle.flush()

    def fileno(self):
        return self.handle.fileno()


def put(path, produce):
    assert path.name == "step100.pt" and path == path.resolve()
    assert path.parent.is_dir() and not path.exists() and not path.is_symlink()
    tmp = path.with_suffix(".pt.writing")
    assert tmp == tmp.resolve() and not tmp.exists()
    at = time.monotonic()
    with tmp.open("xb", buffering=0) as raw:
        sink = Ledger(raw)
        out = sp.Sequential(sink)
        produce(out)
        out.flush()
        os.fsync(raw.fileno())
        assert 0 < sink.amount == raw.tell() < sp.sr.LIMIT
        assert out.stream.nbytes == sink.amount
    assert tmp.stat().st_size == sink.amount and not path.exists()
    # Only actual runs on Windows, where rename refuses an existing path.
    tmp.rename(path)
    assert path.stat().st_size == sink.amount
    result = sink.mark.hexdigest()
    print("pre, cold check pending", sink.amount, result, round(time.monotonic()-at, 2), flush=True)
    return result


def pre(src, out, name, i, arm):
    assert os.name == "nt" and name in ALLOWED and i in (1,2,3) and arm in ALLOWED[name]
    assert out == Path(os.environ["CIRCUIT_V2_HOME"]) and src != out
    assert out == out.resolve() and src == src.resolve() and shutil.disk_usage(out).free >= 17*2**30
    assert not any((p/".git").exists() for p in (out, *out.parents))
    home = sp.sr.vol.split(src, out)
    if name == "temper":
        import temper
        u, _ = temper.install(arm)
        home = temper.area(src, out)
        temper.ready(home, u)
    else:
        import calicor_train as u
    assert u.t is sp.sr.t and sp.sr.streaming is sp.sw
    dest = u.site(home, i, arm)
    assert dest == out/f"v2{name}{i}"/arm and dest == dest.resolve()
    assert all(not (dest/f).exists() for f in ("step100.pt","step100.json","pre.json","fit.json"))
    sp.sw.Sequential = sp.Sequential
    u.t.restore = sp.sr.restore
    sp.sw.install(u.t, out)
    prior = u.t.safe
    writes = []

    def safe(path, producer):
        if path.suffix != ".pt":
            return prior(path, producer)
        assert path == dest/"step100.pt" and not writes
        writes.append(put(path, producer))
        return writes[0]

    u.t.safe = safe
    print("pre adapter", sp.sr.w.digest(Path(__file__)), name, i, arm, flush=True)
    u.learn(home, i, arm, "pre")
    assert writes == [u.w.read(dest/"step100.json")["file"]]
    assert u.w.read(dest/"pre.json")["end"] == 110


def fixture():
    from tempfile import TemporaryDirectory
    import torch
    with TemporaryDirectory() as d:
        f = Path(d).resolve()/"step100.pt"
        x = torch.arange(2688001, dtype=torch.float32)
        value = dict(test=x, alias=x[20:70], empty=x[:0])
        expected = io.BytesIO()
        torch.save(value, expected)
        writer = lambda s: torch.save(value, s)
        mark = put(f,writer)
        assert f.read_bytes() == expected.getvalue()
        with sp.sr.verified(f,mark) as buf:
            r = torch.load(buf, map_location="cpu", weights_only=True)
            assert torch.equal(x,r["test"]) and torch.equal(r["alias"],x[20:70])
            assert r["test"].untyped_storage().data_ptr() == r["alias"].untyped_storage().data_ptr()
        def reject(fn):
            try:
                fn()
            except (OSError,AssertionError,ValueError):
                return
            raise AssertionError("accepted invalid file")
        reject(lambda: put(f,writer))
        assert f.read_bytes() == expected.getvalue()
        with f.open("r+b") as g:
            g.seek(17)
            g.write(bytes([expected.getbuffer()[17]^1]))
        reject(lambda: sp.sr.verified(f,mark))
        with f.open("r+b") as g:
            g.write(expected.getbuffer()[:64])
            g.truncate(64)
        reject(lambda: sp.sr.verified(f,mark))
        class Short(io.BytesIO):
            def write(self,data):
                return super().write(data[:-1])
        reject(lambda: Ledger(Short()).write(b"123"))
    print("Storage identity, cold verification, sharing and four refusal checks passed")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:] == ["test"]:
        fixture()
    else:
        assert len(sys.argv)==6
        pre(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
