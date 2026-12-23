"""Check or restore derived numeric offsets for the private 12-word reuse audit.

Takes the original directory with all text and manifests, a separate directory
of numeric tables, and the digest of the sorted manifests. Does not replace or
remove anything. A restore creates only the missing tables on the original disk.
Offline, Python 3.10 or later. No model inference uses this lookup.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import stat


WIDTH={"keys":8,"locations":4}


def require(ok,reason):
    if not ok:raise ValueError(reason)


def inspect(p,directory=False):
    s=p.lstat()
    require(p.resolve()==p.absolute()and not p.is_symlink()and not(
        getattr(s,"st_file_attributes",0)&stat.FILE_ATTRIBUTE_REPARSE_POINT),"redirected path")
    require(stat.S_ISDIR(s.st_mode)if directory else stat.S_ISREG(s.st_mode)and s.st_nlink==1,"wrong type")
    return s


def stream(path,destination=None):
    stamp=sha256()
    with path.open("rb")as f:
        while True:
            b=f.read(2**20)
            if not b:break
            if destination is not None:require(destination.write(b)==len(b),"write error")
            stamp.update(b)
    return stamp.hexdigest()


def plan(local,pin):
    inspect(local,True)
    receipt=sha256()
    folders=sorted(local.iterdir())
    require(0<len(folders)<=4096,"table count")
    rows=[]
    for p in folders:
        require(re.fullmatch("[a-z]+_[0-9]{3}",p.name),"group")
        inspect(p,True)
        f=p/"manifest.json"
        require(inspect(f).st_size<8192,"large manifest")
        raw=f.read_bytes()
        receipt.update(raw)
        m=json.loads(raw)
        n=m["entries"]
        require(type(n)is int and 0<n<2**32,"entries")
        require(set(m["files"])=={"words",*WIDTH},"manifest")
        for k,mult in WIDTH.items():
            h=m["files"][k]
            require(re.fullmatch("[a-f0-9]{64}",h),"signature")
            rows.append((p.name,k,n*mult,h))
    require(receipt.hexdigest()==pin,"wrong manifest set")
    return rows


def good(p,n,h):
    require(inspect(p).st_size==n and stream(p)==h,"changed table")


def verify(local,archive,pin,restore=False):
    rows=plan(local,pin)
    inspect(archive,True)
    require(local!=archive and local not in archive.parents and archive not in local.parents,"overlap")
    names={r[0]for r in rows}
    require({p.name for p in archive.iterdir()}==names,"group count")
    for name in names:
        inspect(archive/name,True)
        require({p.name for p in (archive/name).iterdir()}==set(WIDTH),"extra or missing table")
    missing=[]
    total=0
    for name,k,n,h in rows:
        p=local/name/k
        good(archive/name/k,n,h)
        total+=n
        if p.exists()or p.is_symlink():good(p,n,h)
        else:missing.append((name,k,n,h))
    if restore:
        need=sum(v[2]for v in missing)
        require(shutil.disk_usage(local).free>need+17*2**30,"space for restore")
        for name,k,n,h in missing:
            inspect(local/name,True)
            p=local/name/k
            with p.open("xb") as out:
                require(stream(archive/name/k,out)==h,"changed source")
                out.flush()
                os.fsync(out.fileno())
            good(p,n,h)
    require(rows==plan(local,pin),"manifests changed")
    return dict(tables=len(rows),bytes=total,missing_before=len(missing),restored=len(missing)if restore else 0)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("local",type=Path,help="original reuse12 folder")
    cli.add_argument("archive",type=Path,help="numeric tables only")
    cli.add_argument("digest")
    cli.add_argument("--restore",action="store_true")
    args=cli.parse_args()
    print(json.dumps(verify(args.local.absolute(),args.archive.absolute(),args.digest,args.restore)))
