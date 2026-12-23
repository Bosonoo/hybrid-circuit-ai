"""Validate PLOTLINE inputs and results locally. No training or provider API."""
from pathlib import Path
import os
import hashlib
import io
import math
import re
import sys
import tarfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_link as link
import plotline_wire as wire
from seafold_vault import check,inspect,floor,HEADER,SIZE,name,reopen,capacity

SCRIPTS=("plotline_cell","plotline_train","plotline_contact","plotline_read")
PAYLOAD=("deck.json","branches.json","forks.i16","dialogue.i16","contacts.json","letter.f32","linked.f32","pooled.f32")


def sig(raw):return hashlib.sha256(raw).hexdigest()


def stamp(v):
    import json
    return sig(json.dumps(v,sort_keys=True,allow_nan=False).encode())


def digest(x):return bool(isinstance(x,str)and re.fullmatch("[0-9a-f]{64}",x))


def extra(archive,receipt,mark,trial,seed):
    check(archive.resolve()==archive and receipt.resolve()==receipt and archive.parent==receipt.parent,"source")
    check(link.digest(receipt)==mark,"pinned plan")
    cfg=link.parse(receipt.read_bytes())
    check(cfg["seed"]==seed and cfg["parent"]==trial and digest(cfg["weights"]),"scope")
    check(archive.stat().st_size==cfg["size"]<=19*2**20 and link.digest(archive)==cfg["addon"],"appendix")
    expected=cfg["files"]
    check(set(expected)==set(PAYLOAD)|{k+".py"for k in SCRIPTS},"membership")
    with tarfile.open(archive,mode="r:")as t:
        check(t.getnames()==sorted(expected),"order")
        for it in t:
            check(it.isfile()and not any((it.uid,it.gid,it.pax_headers,it.uname,it.gname,it.mtime)),"metadata")
            with t.extractfile(it)as file:check(sig(file.read())==expected[it.name],"input")
    return cfg


def packet(arm,raw):
    check(arm in wire.ROUTE.values() and 0<len(raw)<=wire.LIMIT==link.LIMIT,"slot bounds")
    f=io.BytesIO(raw)
    title=wire.header(arm)
    check(f.read(len(title))==title,"schema")
    data={}
    for filename,maxbytes in wire.schema(arm).items():
        n=int.from_bytes(f.read(4),"big")
        check(0<n<=maxbytes,"field length")
        marker=f.read(32)
        content=f.read(n)
        check(len(content)==n and hashlib.sha256(content).digest()==marker,"digest")
        if filename.endswith(".f32"):
            x=np.frombuffer(content,dtype="<f4")
            check(n==maxbytes and np.isfinite(x).all()and len(x)==wire.COEFFICIENTS,"coefficients")
        else:check(type(link.parse(content))is dict,"non-executable records")
        data[filename]=content
    check(not f.read(1),"no trailing bytes")
    return data


def tapes(blob,kind,mask,arm):
    record=link.parse(blob)
    f,d,g=kind
    if f=="retained":tasks={"0","1","2","3"}
    elif f=="open":tasks={"open"}
    else:tasks={"story","math","name","keep","edit"}
    check(set(record)==tasks,"keys")
    for k in tasks:
        z=record[k]
        cap={"story":768,"open":2048}.get(k,12)
        check(set(z)=={"start","end","ids","bad"} and digest(z["start"])and digest(z["end"]),"reply")
        check(len(z["ids"])==len(z["bad"])==12,"row count")
        width=len(z["ids"][0])
        for seq,bad in zip(z["ids"],z["bad"],strict=True):
            check(0<len(seq)==width<=cap and type(bad)is int and 0<=bad<=cap,"reply bound")
            n=1+seq.index(3)if 3 in seq else cap
            check(n<=width and all(type(x)is int and 0<=x<4096 and mask[x]for x in seq[:n]),"legal")
            check(all(x==-1 for x in seq[n:]),"termination")


def verify(source,receipt,arm,raw):
    files=packet(arm,raw)
    cfg=link.parse(receipt.read_bytes())
    checks={k:sig(v)for k,v in files.items()}
    first=link.parse(files["exam.json"])["proof"]
    last=link.parse(files["replay.json"])["proof"]
    check(first==last and first["seed"]==cfg["seed"]and first["arm"]==arm,"replay")
    check(first["source"]==cfg["files"]["deck.json"] and first["reader"]==cfg["files"]["plotline_read.py"],"study")
    check(first["inputs"]==link.digest(source/"queries.json") and cfg["base"]==link.digest(source/"manifest.json"),"held")
    script={k:cfg["files"][k+".py"]for k in SCRIPTS[:3]}
    check(first["files"]==script and digest(first["checks"])and digest(first["net"]),"reader")
    check(sum(sum(q)for q in first["state"])==28197+256+1042 and first["state"][-2:]==[[128,128],[1042]],"state")
    expected="pooled" if arm=="pooled"else "linked"
    check(first["contacts"]==cfg["files"]["contacts.json"] and
          first["field"]==cfg["files"][expected+".f32"],"contact identity")
    check(400<first["ticks"]<200000,"duration")
    mask=link.parse((source/"queries.json").read_bytes())["legal"]
    check(len(mask)==4096 and mask[3],"alphabet")
    tests={}
    for panel in wire.PANELS:
        filename="%s_%d_%d.json"%panel
        tests[filename]=checks[filename]
        tapes(files[filename],panel,mask,arm)
    check(tests==first["records"],"panels")
    if arm!="original":
        pre,fit=[link.parse(files[k+".json"])for k in ("pre","fit")]
        method=pre["method"]
        check(method==fit["method"]and method["seed"]==cfg["seed"]and method["arm"]==arm,"arm")
        check(method["parent"]==cfg["weights"]and method["course"]==cfg["base"]and method["input"]==first["source"],"source")
        check(method["files"]==script and method["device"]=="cuda"and not method["sample"],"settings")
        check([method[k]for k in ("params","batch","steps","split","teacher")]==[wire.COEFFICIENTS,8,1024,64,.35],"size")
        check(method["fork_weight"]==.25 and method["probe"]==0,"additional teaching")
        b=method["contact"]
        check(b["field"]==first["field"] and b["contacts"]==first["contacts"] and
              0.<=b["precision"]<.001 and b["state"]==1042 and 0<=b["fixed"]<=4096
              and digest(b["order"]),"contact practice")
        check(fit["trained"]==checks["active.f32"]!=method["original"],"active")
        check(all(pre[k]==fit[k]and digest(fit[k])for k in ("anchor","witness","checkpoint")),"resume")
        check(pre["updates"][-10:]==fit["updates"][:10],"repeated")
        for log,steps in ((pre,range(1,75)),(fit,range(65,1025))):
            check(len(log["times"])==len(log["updates"])==len(steps)and min(log["times"])>0,"timing")
            for t,q in zip(steps,log["updates"],strict=True):
                check(t==q["n"]and digest(q["words"])and 0<=q["exact"]<=8,"update")
                check(q["targets"]==8 and q["calls"]==27 and len(q["grad"])==8 and all(math.isfinite(x)and x>=0 for x in
                    [q["text"],q["aux"],q["norm"],q["decision"],*q["grad"]]),"gradient")
    return files,checks


def seal(folder,slots,source,receipt,route,raw):
    arm=wire.ROUTE[route]
    _,markers=verify(source,receipt,arm,raw)
    path=name(folder,*route)
    identity=slots[route]
    inspect(path,identity)
    floor(folder)
    with path.open("r+b")as f:
        st=os.fstat(f.fileno())
        check(identity==(st.st_dev,st.st_ino)and f.read()==bytes(SIZE),"slot availability")
        f.seek(HEADER.size)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(HEADER.pack(len(raw),hashlib.sha256(raw).digest()))
        f.flush()
        os.fsync(f.fileno())
    check(reopen(path,identity)==raw,"verified return")
    return markers["replay.json"]


def recover(folder,source,receipt,dest,route):
    capacity(source,15)
    arm=wire.ROUTE[route]
    check(dest.resolve()==dest and dest.parent==source.parent,"location")
    data,code=verify(source,receipt,arm,reopen(name(folder,*route)))
    dest.mkdir(exist_ok=True)
    p=dest/("author_"+arm)
    check(p==p.resolve(),"recovery target")
    p.mkdir(exist_ok=True)
    for k,v in data.items():
        target=p/k
        check(target==target.resolve(),"safe file")
        if not target.exists():
            with target.open("xb")as out:out.write(v)
        check(link.digest(target)==code[k],"return checked")
    return code["replay.json"]
