"""CUEBOOK. Preflight only. Assemble and independently check a bounded addendum.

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
import cuebook_data as d
import cuebook_memory as m
import cuebook_run as u
import seafold_link as link
import seafold_wire as w
import seafold_pack as pack

HERE=Path(__file__).resolve().parent
SCRIPTS=("towline_cell","knotwork_cell","cuebook_memory","cuebook_gate","cuebook_read","cuebook_large")
IMPORTS=set(SCRIPTS)|{"seafold_read","seafold_wire","knotwork_cases","torch","math","sys","hashlib",
                     "numpy","pathlib","time","os"}
CONSTANTS=b"GAIN=20.\nMAX=12\nFADE=.88\n"


def scripts():
    v={}
    assert (d.words.GAIN,d.words.MAX,d.words.FADE)==(20.,12,.88)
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
    v["knotwork_cases.py"]=CONSTANTS
    return v


def folder(h,i):
    assert i in (1,2,3)
    return h/("v2cuebooksource"+str(i))


def assemble(h,i):
    p=folder(h,i)
    src=h/("v2seafoldcourse"+str(i))
    base=src.with_suffix(".tar")
    assert pack.sources()
    proof=w.read(h/("v2seafoldapproved"+str(i))/"lineage.json")
    assert proof["mark"]==w.PARENTS[i-1]==w.digest(h/("v2seafoldapproved"+str(i))/"accepted.f32")
    seal=w.digest(base)
    assert link.input_check(base,seal,w.PARENTS[i-1])==23
    assert w.prepare(src,"cpu")["weights"]==w.PARENTS[i-1]
    assert w.read(src/"queries.json")==pack.prompts(h,i)
    pair,y,_,theory=d.lesson.generate(h,i)
    for name,x in (("aligned",pair[0]),("shuffled",pair[1]),("supervision",y)):
        assert w.digest(src/(name+".i16"))==sha256(x.astype("<i2").tobytes()).hexdigest()
    arrays=d.build(h,i,(pair[0],y))
    fingerprint=w.stamp(m.direct(arrays))
    assert fingerprint==u.PLAN[i-1]
    raw=io.BytesIO()
    np.savez_compressed(raw,**arrays)
    extra=scripts()
    extra["optical.npz"]=raw.getvalue()
    desc=dict(seed=i,inputs=fingerprint,base=w.digest(src/"manifest.json"),
              parent=seal,files={k:sha256(v).hexdigest()for k,v in extra.items()})
    extra["cue.json"]=json.dumps(desc,sort_keys=True,separators=(",",":")).encode("ascii")
    names=set(extra)
    assert not names.intersection({q.name for q in src.iterdir()})
    assert len(names)==9 and len(raw.getvalue())<3*2**20
    p.mkdir(exist_ok=True)
    archive=p/"lesson.tar"
    if not archive.exists():
        with tarfile.open(archive,"x",format=tarfile.USTAR_FORMAT)as t:
            for name in sorted(extra):
                item=tarfile.TarInfo(name)
                v=extra[name]
                item.size=len(v)
                item.mode=0o600
                t.addfile(item,io.BytesIO(v))
    assert archive.resolve()==archive and archive.stat().st_size<4*2**20
    with tarfile.open(archive,"r:")as t:
        assert t.getnames()==sorted(extra)
        for e in t:
            assert e.isfile() and not any((e.uid,e.gid,e.pax_headers,e.uname,e.gname,e.mtime))
            with t.extractfile(e)as f:assert f.read()==extra[e.name]
    package=dict(**desc,addon=w.digest(archive),size=archive.stat().st_size,
                 cue=sha256(extra["cue.json"]).hexdigest(),theory=theory["corpus"],
                 return_program=w.digest(HERE/"cuebook_wire.py"))
    mark=p/"receipt.json"
    if not mark.exists():w.write(mark,package)
    assert w.read(mark)==package
    print(i,seal,package["addon"],package["size"],w.digest(mark),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(u.os.environ["CIRCUIT_V2_HOME"]).resolve()
    for i in map(int,sys.argv[2:]):assemble(h,i)
