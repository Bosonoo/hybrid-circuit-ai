"""Finite, numeric FORESHADOW export. No workspace walks or executable returns.

Each slot label is a transport identifier from SEAFOLD, independent of
treatment. The header and all local checks use the true study arm.
"""
import hashlib
import struct
import sys
from pathlib import Path

ROUTE={("timing","frozen"):"original",("course","aligned"):"persist",
       ("course","shuffled"):"forecast",("course","frozen"):"renew"}
LIMIT=30*1024**2
COEFFICIENTS=4972715
DIRECT=tuple((f,d,g)for f in ("common","novel","far")for d in range(4)for g in range(2))
LATER=tuple(("later",k,g)for k in range(4)for g in range(3))
PANELS=DIRECT+(("retained",0,0),("retained",0,1))+LATER


def schema(arm):
    assert arm in ROUTE.values()
    names={"exam.json":24000,"replay.json":24000}
    if arm!="original":names.update({"active.f32":4*COEFFICIENTS,"pre.json":100000,"fit.json":650000})
    for index in PANELS:names["%s_%d_%d.json"%index]=180000
    return names


def header(arm):
    return ("foreshadow."+arm+"\n").encode("ascii")


def send(root,arm,out):
    start=header(arm)
    out.write(start)
    size=len(start)
    for stem,maximum in schema(arm).items():
        path=root/("author_"+arm)/stem
        if not path.is_file()or path.resolve()!=path or not 0<path.stat().st_size<=maximum:
            raise ValueError("range")
        payload=path.read_bytes()
        size+=len(payload)+36
        if size>LIMIT:raise ValueError("limit")
        out.write(struct.pack(">I",len(payload)))
        out.write(hashlib.sha256(payload).digest())
        out.write(payload)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1]=="." and len(sys.argv)==4
    send(Path(".").resolve(),ROUTE[tuple(sys.argv[2:])],sys.stdout.buffer)
