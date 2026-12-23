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

from concurrent.futures import TimeoutError
from subprocess import TimeoutExpired


STRIDE=768*1024
LANES=4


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
    """Retry only the same sealed bytes and only to a different unused path."""
    require(link.input_check(source,seal,approval)==(23 if approval else 22))
    size=source.stat().st_size
    stride=4*1024**2
    n=math.ceil(size/stride)
    def part(i):
        with source.open("rb")as f:
            f.seek(i*stride)
            data=f.read(stride)
        require(len(data)==min(stride,size-i*stride))
        mark=sha256(data).hexdigest().encode()
        for attempt in range(3):
            name="part%02d_%d"%(i,attempt)
            command="set -C && cat > "+name+" && sha256sum "+name
            try:
                reply,_=call(command,data,210,"send%02d_%d"%(i,attempt),120)
                break
            except (TimeoutError,TimeoutExpired,InterruptedError):
                if attempt==2:raise
                time.sleep(.5)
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
    step=min(STRIDE,math.ceil(size/LANES))
    def part(i):
        amount=min(size-i*step,step)
        cmd="dd if=%s bs=%d skip=%d count=1 status=none"%(name,step,i)
        # Only a read of fixed offsets can be repeated. Never replay
        # a fit, package creation, payment, or failed digest check.
        for attempt in range(3):
            try:
                data,_=call(cmd,b"",105,"get_"+arm+"_%02d_%d"%(i,attempt),amount)
                break
            except (TimeoutError,TimeoutExpired,InterruptedError):
                if attempt==2:raise
                time.sleep(.25)
        require(len(data)==amount)
        return data
    body=b"".join(run_many(math.ceil(size/step),part,progress))
    require(len(body)==size and sha256(body).hexdigest().encode()==receipt[2])
    return body,time.monotonic()-start
