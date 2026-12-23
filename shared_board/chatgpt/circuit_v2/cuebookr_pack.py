"""CUEBOOKR. Preflight only. Assemble and independently check a bounded addendum.

The old writer tar is never modified. No paths from the workspace are walked.
"""
from pathlib import Path
from hashlib import sha256
import ast
import io
import re
import sys
import tarfile
import tokenize
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os
import cuebook_receive as former
import cuebookr_receive as repeat
from cuebook_receive import link

HERE=Path(__file__).resolve().parent
SCRIPTS=("cuebookr_cell","cuebookr_fit","cuebookr_read","cuebookr_large")
IMPORTS=set(SCRIPTS)|{"seafold_wire","cuebook_read","cuebook_gate","cuebook_memory",
                     "torch","math","sys","pathlib","time","os"}
PARENTS=[["b446c25641979c39c0002f920ad698ec4966544da5fca3b8875189fc59a764be","b2979bf0895c0f03031359c0292a40184a86bcd2508fb65e965741e8d5238571"],["731b5155a35a1cc929c06715253b8a571a1a4de9b6d206da2fb6f9b1065a2b74","89046b6598842dd19773c1a4414101a819a651862004494360bd6df91bc49ac2"],["5719ae5bf42392bdb6fc6cadc58cb82b1d753aabd2bcb6a5685ca89fd6300983","0022f0305024444c5a09d252386bed88c7ad35b6e79b511c51b3435af2180861"]]


def scripts():
    v={}
    for name in SCRIPTS:
        f=HERE/(name+".py")
        assert f.resolve()==f and f.is_file()
        raw=f.read_bytes()
        # The source contains infix matrix multiplication. Screen every literal
        # and comment. Ignore only parsed operator positions on a scan copy.
        rows=raw.decode("utf8").splitlines(keepends=True)
        for item in tokenize.tokenize(io.BytesIO(raw).readline):
            if item.type==tokenize.OP and item.string=="@":
                j,k=item.start
                line=rows[j-1]
                assert line[k]=="@"
                rows[j-1]=line[:k]+" "+line[k+1:]
        scanned="".join(rows).encode("utf8")
        assert not re.search(rb"(?i)(?:users[\\/]|[A-Za-z]:[\\/]|https?://|[.\w+-]+@[a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,})",scanned)
        for k in ast.walk(ast.parse(raw)):
            if isinstance(k,ast.ImportFrom):assert k.module.split(".")[0]in IMPORTS
            if isinstance(k,ast.Import):assert all(z.name.split(".")[0]in IMPORTS for z in k.names)
            if isinstance(k,ast.Call)and isinstance(k.func,ast.Name):
                assert k.func.id not in ("exec","eval","compile","__import__")
        v[f.name]=raw
    return v


def assemble(h,i):
    assert i in (1,2,3)
    source=h/("v2seafoldcourse"+str(i))
    approved=h/("v2seafoldapproved"+str(i))
    base=h/("v2cuebooksource"+str(i))
    archive=h/("v2cuebookrsource"+str(i))
    packet=archive/"lesson.tar"
    receipt=archive/"receipt.json"
    mark,proof=PARENTS[i-1]
    ref=base/"receipt.json"
    current=former.extra(base/"lesson.tar",ref,proof,mark,i)
    initial,cfg=former.ticket(source,ref)
    assert current==cfg and link.digest(approved/"accepted.f32")==initial["weights"]
    assert link.input_check(source.with_suffix(".tar"),mark,initial["weights"])==23
    more=scripts()
    assert len(more)==4 and all(k.endswith(".py")for k in more)
    assert not any((source/k).exists()for k in more)
    extra={k:sha256(v).hexdigest()for k,v in more.items()}
    with tarfile.open(base/"lesson.tar","r:")as t:
        for entry in t:
            assert entry.name not in more
            with t.extractfile(entry)as z:more[entry.name]=z.read()
    assert len(more)==13
    archive.mkdir(exist_ok=True)
    assert archive.resolve()==archive
    if not packet.exists():
        with tarfile.open(packet,"x",format=tarfile.USTAR_FORMAT)as t:
            for name,raw in sorted(more.items()):
                entry=tarfile.TarInfo(name)
                entry.size=len(raw)
                entry.mode=0o600
                t.addfile(entry,io.BytesIO(raw))
    desc=dict(cfg,parent_receipt=proof,added=extra,addon=link.digest(packet),
              size=packet.stat().st_size,return_program=link.digest(HERE/"cuebookr_wire.py"))
    raw=json.dumps(desc,sort_keys=True,separators=(",",":")).encode("ascii")
    if not receipt.exists():
        with receipt.open("xb")as t:t.write(raw)
    assert receipt.read_bytes()==raw
    seal=sha256(raw).hexdigest()
    assert repeat.extra(packet,receipt,seal,mark,i)==desc
    assert repeat.ticket(source,receipt)[0]==initial
    for one,two in ((mark,seal),(proof,mark)):
        try:repeat.extra(packet,receipt,one,two,i)
        except (ValueError,RuntimeError,AssertionError):continue
        raise ValueError("expected a rejected signature")
    print(i,mark,desc["addon"],desc["size"],seal,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for i in map(int,sys.argv[2:]):assemble(h,i)
