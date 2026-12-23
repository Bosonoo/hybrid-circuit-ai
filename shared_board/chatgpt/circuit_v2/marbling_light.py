"""Optional compression for the existing sealed synthetic appendix only.

A fixed receiver emits the original bytes. The original transfer code must
still check the digest before it may unpack the file. No change to weights,
lesson generation, programs on the worker, result readers or budgets.
"""
import gzip
from hashlib import sha256
import re

PLAIN="set -C && cat > extra.tar && sha256sum extra.tar"
CODE="import sys,gzip;sys.stdout.buffer.write(gzip.decompress(sys.stdin.buffer.read()))"
SEND="set -C && python -I -B -c '"+CODE+"' > extra.tar && sha256sum extra.tar"


def packed(raw,expected):
    if not isinstance(raw,bytes)or not 0<len(raw)<=15*2**20:
        raise ValueError("appendix size")
    if re.fullmatch("[0-9a-f]{64}",expected)is None or sha256(raw).hexdigest()!=expected:
        raise ValueError("appendix checksum")
    payload=gzip.compress(raw,compresslevel=3,mtime=0)
    if len(payload)>=len(raw)or gzip.decompress(payload)!=raw:
        raise ValueError("appendix round trip")
    return payload


def compact(call,seal):
    def send(cmd,data,timeout,label,cap):
        if label!="data":
            if cmd==PLAIN or cmd==SEND:raise ValueError("unexpected upload")
            return call(cmd,data,timeout,label,cap)
        if (cmd,timeout,cap)!=(PLAIN,320,130):
            raise ValueError("unexpected teaching packet")
        payload=packed(data,seal)
        response,elapsed=call(SEND,payload,timeout,label,cap)
        if response!=seal.encode("ascii")+b"  extra.tar\n":
            raise ValueError("teaching digest")
        print("compressed synthetic course",len(data),len(payload),flush=True)
        return response,elapsed
    return send
