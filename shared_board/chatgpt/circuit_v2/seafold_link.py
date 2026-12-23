"""SEAFOLD transport. Only named, bounded, non-executable result data can return.

The caller is responsible for supervision, secure transport, duration, billing
and teardown. This file has no account or provisioning functions.
"""
from pathlib import Path
import hashlib
import io
import json
import os
import re
import struct
import sys
import tarfile
import math

LIMIT=30*1024**2
WEIGHTS=4524288*4
MAGIC=b"sf-receipt-1\n"
PARTS=tuple("%s_%d_%d.json"%(f,d,g)for f in ("common","novel") for d in range(4)for g in range(2))
PARTS+=("retained_0_0.json","retained_0_1.json")


def expected(kind,arm):
    if kind not in ("timing","course") or arm not in ("aligned","shuffled","frozen"):
        raise ValueError("unknown study")
    files={} if arm=="frozen" else {"pre.json":250000,"fit.json":400000,"editable.f32":WEIGHTS}
    return {**files,"exam.json":16384,"replay.json":16384,
            **{p:1000000 for p in (PARTS[:1]if kind=="timing" else PARTS)}}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def input_check(p,seal,approved=None):
    """Check an outbound package against an independently retained file digest."""
    if p.suffix!=".tar" or not p.is_file() or p.is_symlink() or p!=p.resolve():
        raise ValueError("packet path")
    if p.stat().st_size>230000000 or digest(p)!=seal:
        raise ValueError("packet digest")
    parent=p.with_suffix("")
    cfg=json.loads((parent/"manifest.json").read_bytes())
    inputs={"queries.json","manifest.json","aligned.i16","shuffled.i16","supervision.i16"}
    own=set(cfg["source"])-{"constants"}
    names={s+".py"for s in own}|{"scriptorium_cases.py"}|inputs
    if len(names)!=22 or not all(re.fullmatch("[a-z0-9_]+[.](?:py|json|i16)",x)for x in names):
        raise ValueError("manifest")
    if cfg["weights"]!="random":
        if cfg["weights"]!=approved or not re.fullmatch("[0-9a-f]{64}",approved):
            raise PermissionError("no approved material")
        names.add("initial.f32")
    elif approved is not None:
        raise PermissionError("unused permission")
    with tarfile.open(p,mode="r:")as f:
        if f.getnames()!=sorted(names):
            raise ValueError("packet membership")
        for e in f:
            if not e.isfile() or e.uid or e.gid or e.mtime or e.uname or e.gname or e.pax_headers:
                raise ValueError("packet metadata")
            item=parent/e.name
            if not item.is_file() or item!=item.resolve() or item.stat().st_size!=e.size:
                raise ValueError("input")
            if e.name=="initial.f32":
                code=approved
            elif e.name in inputs:
                code=cfg["data"].get(e.name,digest(item))
            else:
                code=cfg["source"]["constants" if e.name=="scriptorium_cases.py" else e.name[:-3]]
            with f.extractfile(e) as src:
                if hashlib.sha256(src.read()).hexdigest()!=code or digest(item)!=code:
                    raise ValueError("content")
    return len(names)


def transmit(p,kind,arm,stream):
    """Deterministic order, no paths in the stream and no executable objects."""
    stream.write(MAGIC)
    for k,n in expected(kind,arm).items():
        q=p/(kind+"_"+arm)/k
        if not q.is_file() or q.resolve()!=q or q.stat().st_size>n:
            raise ValueError("missing source")
        b=q.read_bytes()
        stream.write(struct.pack(">I",len(b)))
        stream.write(hashlib.sha256(b).digest())
        stream.write(b)
    stream.flush()


def parse(b):
    def unique(pairs):
        r=dict(pairs)
        if len(r)!=len(pairs):
            raise ValueError("repeated field")
        return r
    def number(v):
        n=float(v)
        if not math.isfinite(n):
            raise ValueError("bad number")
        return n
    return json.loads(b.decode("ascii"),object_pairs_hook=unique,parse_constant=number,parse_float=number)


def receive(p,kind,arm,raw):
    if len(raw)>LIMIT:
        raise ValueError("transmission limit")
    stream=io.BytesIO(raw)
    if stream.read(len(MAGIC))!=MAGIC:
        raise ValueError("header")
    packet={}
    for k,n in expected(kind,arm).items():
        length=struct.unpack(">I",stream.read(4))[0]
        if not 0<length<=n or (k.endswith(".f32")and length!=WEIGHTS):
            raise ValueError("file size")
        proof=stream.read(32)
        b=stream.read(length)
        if len(b)!=length or hashlib.sha256(b).digest()!=proof:
            raise ValueError("truncated")
        if k.endswith(".json") and not isinstance(parse(b),dict):
            raise ValueError("receipt")
        packet[k]=b
    if stream.read(1):
        raise ValueError("trailing content")
    q=p/(kind+"_"+arm)
    if p.resolve()!=p or not p.is_dir() or p.is_symlink():
        raise ValueError("destination")
    q.mkdir(exist_ok=False)
    for k,b in packet.items():
        with (q/k).open("xb") as f:
            f.write(b)
    return {k:hashlib.sha256(v).hexdigest()for k,v in packet.items()}


def upper(hourly,storage,down,up,hours,gb_in=12.,gb_out=1.):
    """Add storage only if the given rate excludes it. Margin covers planned risk."""
    values=(hourly,storage,down,up,hours,gb_in,gb_out)
    if not all(type(v)in(int,float)and math.isfinite(v)and v>=0 for v in values):
        raise ValueError("invalid rate")
    return 1.25*((hourly+storage)*hours+down*gb_in+up*gb_out)


if __name__=="__main__":
    if not sys.flags.isolated or sys.flags.optimize:
        raise ValueError("isolated execution required")
    transmit(Path(sys.argv[1]).resolve(),*sys.argv[2:],sys.stdout.buffer)
