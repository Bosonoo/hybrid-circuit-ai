"""Portable, offline, read-back checked copies of pinned research files.

No file discovery, no deserialization of model content, no credential lookup.
The source list is supplied by an independent inventory. Retain its SHA-256
separately. Copy to a new directory. A later check needs only this script,
the inventory, its digest and the copied files. No package dependencies.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import os
import re
import shutil
import stat
import time


def need(value,reason):
    if not value:raise ValueError(reason)


def normal(path,directory):
    info=path.lstat()
    need(not getattr(info,"st_file_attributes",0)&stat.FILE_ATTRIBUTE_REPARSE_POINT,"redirect")
    need(not path.is_symlink()and path.resolve()==path.absolute(),"bad path")
    need(stat.S_ISDIR(info.st_mode)if directory else stat.S_ISREG(info.st_mode),"file type")
    return info


def inspect(path,seal):
    normal(path,False)
    data=path.read_bytes()
    need(sha256(data).hexdigest()==seal,"manifest differs from original")
    rows=json.loads(data)
    need(isinstance(rows,list)and 0<len(rows)<=5000,"count")
    seen=set()
    for r in rows:
        need(isinstance(r,list)and len(r)==3,"row")
        name,size,proof=r
        parts=name.split("/")
        need(2<=len(parts)<=5 and len(name)<175,"length")
        need(all(re.fullmatch("[a-z0-9_][a-z0-9._-]{0,75}",k)and not k.endswith(".")
            and not PurePosixPath(k).is_absolute()for k in parts),"components")
        need(all(not re.fullmatch(r"(?i)(con|aux|prn|nul|com[0-9]|lpt[0-9])",k.split(".")[0])for k in parts),"reserved")
        need(name.startswith("v2")and not name.startswith("v2workspace")and name not in seen,"scope")
        need(name.endswith((".pt",".npz",".f32",".json",".jsonl",".tar")),"type")
        need(type(size)==int and 0<size<=2**33 and re.fullmatch("[a-f0-9]{64}",proof),"size or hash")
        seen.add(name)
    return rows


def under(root,item,make=False):
    p=root
    for piece in item.split("/")[:-1]:
        p=p/piece
        if make and not p.exists():p.mkdir()
        normal(p,True)
    return p/item.split("/")[-1]


def stream(src,destination=None):
    h=sha256()
    n=0
    while True:
        data=src.read(2**20)
        if not data:break
        if destination is not None:need(destination.write(data)==len(data),"short write")
        n+=len(data)
        h.update(data)
    return n,h.hexdigest()


def readback(path,size,proof):
    need(normal(path,False).st_size==size,"length")
    with path.open("rb")as src:need(stream(src)==(size,proof),"readback")


def verify(root,rows):
    normal(root,True)
    n=0
    for name,size,proof in rows:
        readback(under(root,name),size,proof)
        n+=size
    return n


def duplicate(source,destination,rows):
    normal(source,True)
    normal(destination.parent,True)
    need(source!=destination and source not in destination.parents and destination not in source.parents,"overlap")
    need(not destination.exists()and not destination.is_symlink(),"requires fresh destination")
    total=sum(r[1]for r in rows)
    need(shutil.disk_usage(destination.parent).free>total+len(rows)*2**19+2**30,"capacity")
    for name,size,_ in rows:
        need(normal(under(source,name),False).st_size==size,"missing or changed source")
    destination.mkdir()
    start=time.monotonic()
    amount=0
    for j,(name,size,digest)in enumerate(rows,1):
        p=under(source,name)
        target=under(destination,name,True)
        info=normal(p,False)
        with p.open("rb")as src,target.open("xb")as out:
            measured=stream(src,out)
            out.flush()
            os.fsync(out.fileno())
        need(measured==(size,digest),"source content changed")
        now=normal(p,False)
        need((info.st_size,info.st_mtime_ns)==(now.st_size,now.st_mtime_ns),"source in use")
        readback(target,size,digest)
        amount+=size
        if j%30==0 or j==len(rows):
            print("copied and checked",j,len(rows),amount,round(time.monotonic()-start,2),flush=True)
    return amount


def run():
    args=ArgumentParser(description=__doc__)
    args.add_argument("inventory",type=Path)
    args.add_argument("sha256")
    args.add_argument("directory",type=Path)
    args.add_argument("--copy-from",type=Path)
    opts=args.parse_args()
    start=time.monotonic()
    manifest=opts.inventory.absolute()
    plan=inspect(manifest,opts.sha256)
    target=opts.directory.absolute()
    copied=opts.copy_from is not None
    if copied:amount=duplicate(opts.copy_from.absolute(),target,plan)
    else:amount=verify(target,plan)
    need(amount==sum(r[1]for r in plan),"total")
    need(plan==inspect(manifest,opts.sha256),"inventory changed")
    print(json.dumps(dict(files=len(plan),size=amount,source=opts.sha256,copy=copied,
                    checked=True,elapsed=round(time.monotonic()-start,3))),flush=True)


if __name__=="__main__":run()
