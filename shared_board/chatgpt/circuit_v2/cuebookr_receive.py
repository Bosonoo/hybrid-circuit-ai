"""CUEBOOKR. Validate a bounded result in memory, then seal, reopen and recover.

The worker supplies data only. File names, limits and attribution come from
the local study. No remote paths, objects, pickled weights or HTML are used.
"""
from pathlib import Path
import hashlib
import math
import io
import struct
import os
import sys
import re
import tarfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_wire as wire
import seafold_link as link
from seafold_vault import check,inspect,floor,HEADER,SIZE,name,reopen,capacity


def sig(b):return hashlib.sha256(b).hexdigest()


def packet(raw):
    check(0<len(raw)<=wire.LIMIT==link.LIMIT,"bounds")
    stream=io.BytesIO(raw)
    check(stream.read(len(wire.HEADER))==wire.HEADER,"schema")
    content={}
    for field,bound in wire.schema().items():
        n=int.from_bytes(stream.read(4),"big")
        check(0<n<=bound,"value length")
        mark=stream.read(32)
        payload=stream.read(n)
        check(len(payload)==n and hashlib.sha256(payload).digest()==mark,"wire checksum")
        if field.endswith(".json"):check(type(link.parse(payload))==dict,"data")
        else:
            check(field.endswith(".f32") and n%4==0,"numeric size")
            x=np.frombuffer(payload,dtype="<f4")
            check(np.isfinite(x).all()and np.max(abs(x))<100000,"numeric range")
        content[field]=payload
    check(not stream.read(1),"trailing")
    return content


def ticket(base,receipt):
    check(base.resolve()==base and receipt.resolve()==receipt,"path")
    info=link.parse((base/"manifest.json").read_bytes())
    cfg=link.parse(receipt.read_bytes())
    check(cfg["base"]==link.digest(base/"manifest.json") and info["seed"]==cfg["seed"],"data")
    check(info["weights"]!="random"and info["weights"]==link.digest(base/"initial.f32"),"input")
    return info,cfg


def verify(base,receipt,raw):
    info,cfg=ticket(base,receipt)
    data=packet(raw)
    code={k:sig(v)for k,v in data.items()}
    def get(k):return link.parse(data[k+".json"])
    prep,fit=map(get,("course_aligned/pre","course_aligned/fit"))
    plan=prep["method"]
    check(plan==fit["method"] and plan["seed"]==info["seed"]and plan["parent"]==info["weights"],"actor")
    check(plan["input"]==cfg["base"]and plan["device"]=="cuda"and plan["course"]=="aligned","split")
    check(tuple(plan[k]for k in ("batch","ticks","split","editable","total","steps"))==
             (16,224,60,4524288,52464160,360),"course")
    check(len(data["course_aligned/editable.f32"])==4524288*4 and
        code["course_aligned/editable.f32"]==fit["trained"]!=plan["original"],"layer")
    check(all(prep[n]==fit[n]for n in ("anchor","witness","checkpoint")) and
        prep["updates"][-10:]==fit["updates"][:10],"recovery")
    for z,first,last in ((prep,1,70),(fit,61,360)):
        check(z["first"]==first and z["last"]==last and z["wall"]>=sum(z["seconds"])>0,"resource")
        for j,row,t in zip(range(first,last+1),z["updates"],z["seconds"],strict=True):
            check(row["step"]==j and 0<=row["exact"]<=16 and 0<=row["loss"]<1.e5 and 0<row["norm"]<1.e8 and t>0,"learning")
    setup=get("cuebook/settings")
    origin=dict(actor="onceballadlarge",stream=cfg["inputs"],methods=cfg["cue"],author=code["course_aligned/fit.json"])
    check(setup["source"]==origin and setup["seed"]==cfg["seed"]and setup["data"]==cfg["inputs"],"new task")
    check(setup["arms"]==["off","learned","scrambled","exchange"]and setup["ticks"]==1152 and setup["epochs"]==8,"schedule")
    x=get("cuebook/training")
    check(x["settings"]==code["cuebook/settings.json"] and x["mixture"]==code["cuebook/mixture.f32"],"fit")
    ev=x["evidence"]
    check(ev["reader"]==code["cuebook/reader.f32"]==setup["memory"]and ev["learnt"]==21401,"fixed")
    check(len(data["cuebook/reader.f32"])==21353*4 and len(data["cuebook/mixture.f32"])==48*4,"scope")
    mix=np.frombuffer(data["cuebook/mixture.f32"],dtype="<f4").reshape(3,16)
    check((mix>=0).all() and np.allclose(mix.sum(1),1),"mixture")
    for z,n in ((ev["memory"],360),(ev["query"],180)):
        check(len(z)==n and all(0<=a<1.e4 and 0<=b<1.e8 for a,b in z),"rebuild")
    for arm in ("learned","scrambled"):
        v=x["records"][arm]
        path="cuebook/"+arm+".f32"
        check(v["values"]==code[path]and len(data[path])==4*ev["gate"]and ev["gate"]==5*(ev["columns"]+1),"switch")
        check(40000<=v["rows"]<=45000 and len(v["updates"])==8*math.ceil(v["rows"]/256),"examples")
        check(sum(y[2]for y in v["updates"])==8*v["rows"],"epochs")
        check(all(0<=a<1.e4 and 0<=b<1.e8 and 1<=n<=256 and 0<=min(j,k)<=max(j,k)<=n for a,b,n,j,k in v["updates"]),"gate train")
    contact=get("cuebookr/settings")
    k=contact["active"]
    check(contact["seed"]==info["seed"]and contact["arms"]==list(wire.ARMS),"study")
    check(contact["author"]==setup["writer"] and contact["reader"]==sig(data["cuebook/reader.f32"]+
          data["cuebook/learned.f32"]),"author")
    check(k==sorted(set(k))and 16<len(k)<2048 and k[0]==3 and min(k[1:])>=8 and max(k)<4096,"vocab")
    n=192*(2*len(k)+395)
    check(contact["parameters"]==n and tuple(contact[k]for k in ("gain","rank","span","epochs","rate","batch","rng"))==
          (10.,192,72,12,.008,256,16745323),"design")
    refs=contact["prior"]
    check(refs["parent"]==code["cuebook/training.json"]and refs["timing"]==code["cuebook/learned.f32"],"path")
    expected={s:link.digest(Path(__file__).resolve().parent/(s+".py")) for s in
              ("cuebookr_cell","cuebookr_fit","cuebookr_read","cuebook_gate","cuebook_memory","cuebook_read","seafold_read")}
    check(refs["modules"]==expected,"code")
    course=get("cuebookr/training")
    check(course["settings"]==code["cuebookr/settings.json"]and course["wall"]>course["extract"]>0,"clock")
    audit=course["audit"]
    rows=audit["positions"]
    check(1152==audit["episodes"]<=audit["paired"]<=rows==x["records"]["learned"]["rows"],"positions")
    check(0<=audit["error"]<=.00002 and all(re.fullmatch("[a-f0-9]{64}",v)for v in audit["values"]),"loss")
    linked=course["records"]["linked"]
    for arm in ("linked","permuted"):
        z=course["records"][arm]
        source="cuebookr/"+arm+".f32"
        check(z["first"]==linked["first"] and z["first"]!=z["last"]==code[source],"learned")
        check((z["last"]==linked["last"])==(arm=="linked"),"control")
        check(n==z["size"]and len(data[source])==4*n and z["seconds"]>0,"values")
        log=z["steps"]
        check(len(log)==12*math.ceil(rows/256) and sum(q[0]for q in log)==12*rows,"exposure")
        check(all(1<=u[0]<=256 and len(u)==6 and all(0<=v<1.e8 for v in u[1:])for u in log),"trace")
        check(log[0][3]==log[0][4]==0<log[0][5]and min(log[1][3:])>0,"gradient")
        check(len(z["plans"])==12 and all(q[0]==linked["plans"][j][0] and
               (q[2]==1152)==(arm=="linked")for j,q in enumerate(z["plans"])),"shuffling")
    view=get("cuebookr/exam")["proof"]
    check(view==get("cuebookr/replay")["proof"] and view["width"]==28197,"repeat")
    check(view["learnt"]==code["cuebookr/training.json"]and view["device"]=="cuda","origin")
    check(view["teacher"]==setup["writer"]!=plan["parent"],"writer")
    check(set(view["results"])==set(wire.ARMS),"arms")
    for arm in wire.ARMS:
        hashes=view["results"][arm]
        check(set(hashes)==set(wire.PANELS)and view["ticks"][arm]>0,"panels")
        for filename in wire.PANELS:
            key="cuebookr/"+arm+"_"+filename
            check(hashes[filename]==code[key],"replay")
            row=link.parse(data[key])
            old=filename.startswith("retained")
            names=set("0123")if old else {"story","job","tool","effect","instant","delayed","interruption","reset"}
            check(set(row["output"])==(names if old else names|{"account"}),"answers")
            check(set(row["trace"])==names,"pressures")
            for f in names:
                z=row["output"][f]
                check(len(z["ids"])==len(z["bad"])==12,"streams")
                limit=192 if f=="story"else 12
                for ids,bad in zip(z["ids"],z["bad"],strict=True):
                    check(0<len(ids)<=limit and type(bad)==int and 0<=bad<=len(ids),"actions")
                    stop=ids.index(3) if 3 in ids else limit
                    check(stop<len(ids)or(len(ids)==limit and 3 not in ids),"length")
                    check(all(type(t)==int and 8<=t<4096 for t in ids[:stop])and all(t==-1 for t in ids[stop+1:]),"pieces")
                pressure=row["trace"][f]["gates"]
                check(len(pressure)==12 and all(len(z["ids"][j])==len(s) for j,s in enumerate(pressure)),"alignment")
                check(all(len(v)==5 and all(type(t)==int and 0<=t<=10000 for t in v)for s in pressure for v in s),"readout")
    return data,code


def seal(folder,slots,base,receipt,raw):
    _,code=verify(base,receipt,raw)
    ident=slots["course","aligned"]
    path=name(folder,"course","aligned")
    inspect(path,ident)
    floor(folder)
    with path.open("r+b")as f:
        stat=os.fstat(f.fileno())
        check((stat.st_dev,stat.st_ino)==ident and f.read()==bytes(SIZE),"slot unavailable")
        f.seek(HEADER.size)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(HEADER.pack(len(raw),hashlib.sha256(raw).digest()))
        f.flush()
        os.fsync(f.fileno())
    check(reopen(path,ident)==raw,"reserved read")
    return code["cuebookr/replay.json"]


def unpack(folder,base,receipt,out):
    capacity(base,15)
    check(out.resolve()==out and out.parent==base.parent and not out.exists(),"new folder")
    raw=reopen(name(folder,"course","aligned"))
    data,code=verify(base,receipt,raw)
    out.mkdir(exist_ok=False)
    for sub in ("course_aligned","cuebook"):(out/sub).mkdir(exist_ok=False)
    def final(k):return out/k.removeprefix("cuebookr/")
    check(len(set(map(final,data)))==len(data),"destination")
    for k,v in data.items():
        with final(k).open("xb")as f:f.write(v)
    check(all(code[f]==link.digest(final(f))for f in data),"restored")
    return code["cuebookr/replay.json"]


def extra(archive,receipt,mark,trial,seed):
    """Reject changed inputs before delivering the independent second packet."""
    check(archive.resolve()==archive and receipt.resolve()==receipt and archive.parent==receipt.parent,"source")
    check(link.digest(receipt)==mark,"sealed plan")
    cfg=link.parse(receipt.read_bytes())
    check(cfg["seed"]==seed and cfg["parent"]==trial,"scope")
    check(archive.stat().st_size==cfg["size"]<=4*2**20 and link.digest(archive)==cfg["addon"],"addon")
    wanted=dict(cfg["files"],**cfg["added"],**{"cue.json":cfg["cue"]})
    check(set(wanted)=={"optical.npz","cue.json","towline_cell.py","knotwork_cell.py","knotwork_cases.py",
                        "cuebook_memory.py","cuebook_gate.py","cuebook_read.py","cuebook_large.py",
                        "cuebookr_cell.py","cuebookr_fit.py","cuebookr_read.py","cuebookr_large.py"},"membership")
    with tarfile.open(archive,mode="r:")as t:
        check(t.getnames()==sorted(wanted),"order")
        for item in t:
            check(item.isfile()and not any((item.uid,item.gid,item.pax_headers,item.uname,item.gname,item.mtime)),"metadata")
            with t.extractfile(item)as z:check(sig(z.read())==wanted[item.name],"input")
    return cfg
