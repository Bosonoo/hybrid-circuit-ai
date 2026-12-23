"""Private, preallocated SEAFOLD return slots. No network, account or provisioner.

Reserve three separate files before an order. A slot is filled once, body
before checksum. Validate bounded data and read the sealed bytes back before
release. Unpack only to a fresh local folder, after checking space again.
"""
from hashlib import sha256
from pathlib import Path
import io
import math
import os
import shutil
import struct
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_link as link

HEADER=struct.Struct(">Q32s")
SIZE=HEADER.size+link.LIMIT
GIB=1<<30


def check(v,message):
    if not v:
        raise ValueError(message)


def capacity(base,limit=15):
    check(shutil.disk_usage(base).free>limit*GIB,"local headroom")


def floor(base,seconds=60):
    """No new allocation. Allow a brief pause if system headroom gets tight."""
    end=time.monotonic()+seconds
    while shutil.disk_usage(base).free<=12*GIB:
        check(time.monotonic()<end,"system reserve")
        time.sleep(3)


def allocated(path):
    if os.name!="nt":
        return path.stat().st_blocks*512
    import ctypes as c
    call=c.WinDLL("kernel32",use_last_error=True).GetCompressedFileSizeW
    call.argtypes=(c.c_wchar_p,c.POINTER(c.c_uint32))
    call.restype=c.c_uint32
    high=c.c_uint32()
    c.set_last_error(0)
    low=call(str(path),c.byref(high))
    if low==0xffffffff and c.get_last_error():
        raise c.WinError(c.get_last_error())
    return (high.value<<32)+low


def decode(raw,mode,arm):
    check(0<len(raw)<=link.LIMIT,"bounds")
    stream=io.BytesIO(raw)
    check(stream.read(len(link.MAGIC))==link.MAGIC,"magic")
    packet={}
    for k,limit in link.expected(mode,arm).items():
        four=stream.read(4)
        check(len(four)==4,"header")
        n=int.from_bytes(four,"big")
        check(0<n<=limit and (not k.endswith(".f32") or n==link.WEIGHTS),"length")
        proof=stream.read(32)
        b=stream.read(n)
        check(len(b)==n and sha256(b).digest()==proof,"file check")
        if k.endswith(".json"):
            check(isinstance(link.parse(b),dict),"data")
        packet[k]=b
    check(not stream.read(1),"extra data")
    return packet


def check_run(source,packet,arm,mode):
    files=link.expected(mode,arm)
    check(set(packet)==set(files),"returned list")
    wire={k:sha256(b).hexdigest() for k,b in packet.items()}
    info=link.parse((source/"manifest.json").read_bytes())
    seal=link.digest(source/"manifest.json")
    trained=arm!="frozen"
    if trained:
       a,b=[link.parse(packet[n+".json"]) for n in ("pre","fit")]
       cfg=a["method"]
       u=11 if mode=="timing" else 360
       check(cfg==b['method'] and cfg["device"]=="cuda" and cfg["input"]==seal and cfg["course"]==arm and cfg['setup']==mode and cfg["seed"]==info["seed"],"training task")
       check([cfg[k] for k in ('batch','ticks','editable','total','serial','steps')]==[16,224,4524288,52464160,0,360],"architecture")
       split=1 if mode=="timing" else 60
       check(a['saved']==split and b["saved"]==u and len(a['updates'])==split+10 and len(b["updates"])==u-split,"iteration")
       check(all(a[k]==b[k]for k in ("checkpoint","witness","anchor")) and a["updates"][-10:]==b["updates"][:10],"restart")
       check(wire["editable.f32"]==b["trained"]!=cfg["original"],"returned")
       import numpy as np
       check(np.isfinite(np.frombuffer(packet["editable.f32"],dtype="<f4")).all(),"nonfinite parameter")
       for r in a['updates']+b['updates']:
           check(math.isfinite(float(r["loss"])+float(r["norm"])) and float(r["norm"])>0,"finite")
       print('train loop',u,round(a['wall'],3),round(b['wall'],3),round(sum(b["seconds"])/len(b["seconds"]),4),round(a["updates"][0]["loss"],4),round(b["updates"][-1]["loss"],4),flush=True)
    e,f=[link.parse(packet[n+".json"])for n in ('exam','replay')]
    marks=e["proof"]
    check(marks==f["proof"] and marks["steps"]>0 and marks["fields"]==28197 and marks["scheme"]==seal,"replay")
    if trained: check(marks['start']==cfg['parent'] and marks['final']!=marks['start'],'origin')
    else:check(marks["start"]==marks["final"],"fixed")
    if info["weights"]!="random":check(marks['start']==info['weights'],'base')
    check(marks['results']=={k:v for k,v in wire.items()if k in link.PARTS},"proof")
    print('answer loop',marks['steps'],round(e['wall'],2),round(f['wall'],2),flush=True)
    return wire


def name(folder,mode,arm):
    link.expected(mode,arm)
    check(folder==folder.resolve() and folder.is_dir(),"slot parent")
    return folder/(mode+"_"+arm+".slot")


def inspect(p,identity=None):
    st=p.stat()
    check(p==p.resolve() and p.is_file() and st.st_nlink==1,"slot location")
    check(st.st_size==SIZE and allocated(p)>=SIZE,"unallocated")
    pair=st.st_dev,st.st_ino
    check(identity is None or pair==identity,"slot replaced")
    return pair


def reserve(folder,phases):
    slots={}
    for mode,arm in phases:
        capacity(folder,16)
        path=name(folder,mode,arm)
        with path.open("xb") as f:
            for _ in range(link.LIMIT//2**20):
                f.write(bytes(2**20))
            f.write(bytes(HEADER.size))
            f.flush()
            os.fsync(f.fileno())
        slots[mode,arm]=inspect(path)
    capacity(folder,16)
    return slots


def reopen(path,identity=None):
    inspect(path,identity)
    with path.open("rb") as f:
        n,proof=HEADER.unpack(f.read(HEADER.size))
        check(0<n<=link.LIMIT,"empty or invalid slot")
        b=f.read(n)
        check(len(b)==n and sha256(b).digest()==proof,"slot hash")
        check(f.read()==bytes(link.LIMIT-n),"slot padding")
    return b


def seal(folder,slots,source,mode,arm,raw):
    wire=check_run(source,decode(raw,mode,arm),arm,mode)
    path=name(folder,mode,arm)
    identity=slots[mode,arm]
    inspect(path,identity)
    floor(folder)
    with path.open("r+b") as f:
        st=os.fstat(f.fileno())
        check(identity==(st.st_dev,st.st_ino),"replaced")
        check(f.read()==bytes(SIZE),"slot already used")
        f.seek(HEADER.size)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(HEADER.pack(len(raw),sha256(raw).digest()))
        f.flush()
        os.fsync(f.fileno())
    check(reopen(path,identity)==raw,"recovery")
    return wire["replay.json"]


def unpack(folder,source,mode,arm):
    capacity(source)
    check(source.resolve()==source and source.is_dir(),"source")
    raw=reopen(name(folder,mode,arm))
    expected=check_run(source,decode(raw,mode,arm),arm,mode)
    capacity(source)
    wire=link.receive(source,mode,arm,raw)
    out=source/(mode+"_"+arm)
    check(wire==expected and all(link.digest(out/k)==d for k,d in wire.items()),"unpack")
    return wire["replay.json"]


if __name__=="__main__":
    check(sys.flags.isolated and not sys.flags.optimize,"isolated Python")
    print(unpack(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:]))
