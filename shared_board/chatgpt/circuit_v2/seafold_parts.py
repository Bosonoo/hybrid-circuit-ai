"""Bounded SEAFOLD transfer. No provider, key, network or billing code here.

The caller supplies a private isolated session, deadline-bound command transport
and clock. Use a new directory for each worker. Verify packets on both ends.
Only fixed commands, numbered parts, numerical results and approved file digests
cross the interface. Never use downloaded command text or remote filenames.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import math
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_link as link

STRIDE=4*1024**2
LANES=8


def require(value):
    if not value:
        raise ValueError("segmented transfer check")


def run_many(n,work,step):
    require(0<n<=64)
    done=[]
    with ThreadPoolExecutor(max_workers=LANES) as owned:
        for low in range(0,n,LANES):
            high=min(n,low+LANES)
            done.extend(owned.map(work,range(low,high)))
            step(high,n)
    return done


def push(source,seal,approval,call,progress):
    """Upload an independently pinned archive, never a directory or user file list."""
    require(link.input_check(source,seal,approval)==(23 if approval else 22))
    size=source.stat().st_size
    n=math.ceil(size/STRIDE)
    def part(i):
        name="part%02d"%i
        with source.open("rb")as f:
            f.seek(i*STRIDE)
            data=f.read(STRIDE)
        require(len(data)==min(STRIDE,size-i*STRIDE))
        mark=sha256(data).hexdigest().encode()
        reply,_=call("set -C && cat > "+name+" && sha256sum "+name,data,300,"send%02d"%i,120)
        require(reply==mark+b"  "+name.encode()+b"\n")
        return name
    start=time.monotonic()
    parts=run_many(n,part,progress)
    command="set -C && cat "+" ".join(parts)+" > payload.tar && sha256sum payload.tar"
    response,_=call(command,b"",80,"join",120)
    require(response==seal.encode()+b"  payload.tar\n" and link.digest(source)==seal)
    out,_=call("tar -xf payload.tar",b"",135,"unpack",100)
    require(out==b"")
    return dict(sent=size,parts=n,seconds=time.monotonic()-start,packet=seal)


def pull(kind,arm,header,tool,call,progress):
    """One assembled envelope per arm. The local parser verifies each file again."""
    link.expected(kind,arm)
    require(kind in ("timing","course") and arm in ("aligned","shuffled","frozen"))
    require(sha256(tool).hexdigest()==header)
    label=kind+"_"+arm
    name="returned_"+label
    cmd=("set -C && python -I -B - . "+kind+" "+arm+" > "+name+
         " && wc -c < "+name+" && sha256sum "+name)
    start=time.monotonic()
    out,_=call(cmd,tool,90,"pack_"+arm,180)
    receipt=re.fullmatch(rb"([0-9]{1,8})\n([0-9a-f]{64})  "+name.encode()+rb"\n",out)
    require(receipt is not None)
    size=int(receipt[1])
    require(0<size<=link.LIMIT)
    step=math.ceil(size/LANES)
    def part(i):
        amount=min(size-i*step,step)
        cmd="dd if=%s bs=%d skip=%d count=1 status=none"%(name,step,i)
        data,_=call(cmd,b"",270,"get_"+arm+"_%d"%i,amount)
        require(len(data)==amount)
        return data
    body=b"".join(run_many(math.ceil(size/step),part,progress))
    require(len(body)==size and sha256(body).hexdigest().encode()==receipt[2])
    return body,time.monotonic()-start
