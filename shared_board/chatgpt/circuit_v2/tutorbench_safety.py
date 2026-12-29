"""Local operating envelope and append-only receipts for TUTORBENCH."""
from pathlib import Path
import ctypes
import io
import json
import os
import shutil
import stat
import sys
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
from tutorbench_cases import digest

MIB = 1 << 20
FLOOR = 17 << 30
MAXIMUM = 110*MIB
HOME = "v2tutorbench30"
START = time.monotonic()


class Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in "phys avail commit headroom virt unused other".split()]


class Process(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in
        "peak_set current_set peak_pool pool peak_np np page peak_page private".split()]


def mem():
    kernel = ctypes.windll.kernel32
    report = Memory()
    report.length = ctypes.sizeof(report)
    assert kernel.GlobalMemoryStatusEx(ctypes.byref(report))
    stats = Process()
    stats.size = ctypes.sizeof(stats)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(stats), stats.size)
    return dict(available=report.avail//MIB, commit=report.headroom//MIB, peak=stats.peak_page//MIB)


def safe(p):
    assert p.is_absolute() and p.drive.upper() == "C:" and ".." not in p.parts
    for part in (*reversed(p.parents), p):
        try:
            attr = part.lstat().st_file_attributes
        except FileNotFoundError:
            continue
        assert not attr & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return p


def start(h, teacher_only=False):
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
    assert os.name == "nt" and safe(h).is_dir() and h.name == "hybrid-circuit-v2"
    kernel = ctypes.windll.kernel32
    assert kernel.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    assert kernel.GetPriorityClass(ctypes.c_void_p(-1)) == 0x4000
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[env] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    status = mem()
    print("TUTORBENCH launch", status, flush=True)
    physical, headroom = (2001, 4601) if teacher_only else (2400, 4301)
    if status["available"] < physical or status["commit"] < headroom:
        raise SystemExit("Insufficient launch headroom")
    assert shutil.disk_usage(h).free > FLOOR+MAXIMUM
    d = safe(h/HOME)
    d.mkdir(exist_ok=True)
    assert not any((v/".git").exists() for v in (d, *d.parents))
    guard(d)
    return d


def guard(d, reserve=0, seconds=1200):
    assert safe(d).name == HOME and time.monotonic()-START < seconds
    files = [safe(p) for p in d.iterdir()]
    assert all(v.is_file() for v in files)
    assert sum(v.stat().st_size for v in files)+reserve <= MAXIMUM
    assert shutil.disk_usage(d).free > FLOOR+reserve
    state = mem()
    if state["commit"] < 1536:
        raise MemoryError(state)
    return state


def data(d, name):
    assert Path(name).name == name
    return safe(d/name)


def write(d, name, payload):
    assert isinstance(payload, bytes)
    guard(d, len(payload))
    p = data(d, name)
    with p.open("xb") as f:
        f.write(payload)
    assert p.read_bytes() == payload


def receipt(d, name, proof):
    rec = dict(proof=proof, digest=digest(proof), seconds=time.monotonic()-START, memory=mem())
    write(d, name+".json", json.dumps(rec, sort_keys=True, separators=(",", ":")).encode())
    return rec["digest"]


def read(d, name):
    rec = json.loads(data(d, name+".json").read_bytes())
    assert rec["digest"] == digest(rec["proof"])
    return rec["proof"]


def weights(d, name, values):
    import torch
    buf = io.BytesIO()
    torch.save(values, buf)
    write(d, name+".pt", buf.getvalue())


def load(d, name):
    import torch
    return torch.load(data(d, name+".pt"), map_location="cpu", weights_only=True)
