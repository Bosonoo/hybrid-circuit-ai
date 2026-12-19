"""Rebuild a second approved evaluation pack from verified, shared blocks.

Offline only. Never scans for files to include. All input names and digests
must come from the two existing deployment manifests. Local operator pins
both manifest hashes. Never reads or writes a live companion state.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib


CHUNK=4096


def require(ok):
    if not ok:
        raise ValueError("Incompatible or damaged evaluation pack")


def stamp(blob):
    return hashlib.sha256(blob).hexdigest()


def verify(raw,digest):
    require(stamp(raw)==digest)
    return raw


def manifest(raw,digest):
    table=json.loads(verify(raw,digest))
    require(table["seeds"]==[1,2,3])
    require(table["model"] in ("greet","lantern","halo","beacon","lucid","spectra","lens","bifocal"))
    for k,v in table["files"].items():
        require(re.fullmatch(r"[a-zA-Z0-9_./-]+",k) and not k.startswith("/") and ".." not in k)
        require(k.startswith(("src/","data/")) or k=="public.tar")
        require(re.fullmatch("[a-f0-9]{64}",v))
    return table


def source(folder,key,table):
    path=folder/key
    require(path.resolve().is_relative_to(folder.resolve()) and path.is_file())
    return verify(path.read_bytes(),table["files"][key])


def common(key,before,after):
    if key in before["files"]:
        return key
    parts=key.split("/")
    if len(parts)==3 and parts[2]=="deploy.pt":
        require(re.fullmatch("v2"+after["model"]+"[123]",parts[1]))
        return "data/v2"+before["model"]+parts[1][-1]+"/deploy.pt"
    return None


def blocks(raw,previous):
    changed=[]
    for i in range(0,len(raw),CHUNK):
        blob=raw[i:i+CHUNK]
        if blob==previous[i:i+CHUNK]:
            continue
        # A changed zip header can move every later tensor. Reuse only exact
        # bytes from this manifest's own predecessor within one block.
        j=previous.find(blob,max(0,i-CHUNK),i+2*CHUNK) if len(blob)==CHUNK else -1
        changed.append((i,j if j>=0 else base64.b64encode(blob).decode("ascii")))
    return changed


def apply(previous,n,changes):
    require(0<=n<300000000)
    data=bytearray(previous[:n])
    data.extend(bytes(n-len(data)))
    last=-1
    for start,value in changes:
        require(type(start)==int and last<start<n and start%CHUNK==0)
        if type(value)==int:
            require(0<=value<=len(previous)-CHUNK and abs(value-start)<=CHUNK)
            blob=previous[value:value+CHUNK]
        else:
            blob=base64.b64decode(value,validate=True)
        require(len(blob)==min(n-start,CHUNK))
        data[start:start+len(blob)]=blob
        last=start
    return bytes(data)


def create(a):
    before=manifest((a.base/"pack.json").read_bytes(),a.before)
    header=(a.source/"pack.json").read_bytes()
    after=manifest(header,a.after)
    require(before["model"]=="greet" and before["glyphs"]==after["glyphs"])
    changes={}
    for k,wanted in after["files"].items():
        raw=source(a.source,k,after)
        if before["files"].get(k)==wanted:
            require(raw==source(a.base,k,before))
            continue
        ref=common(k,before,after)
        previous=source(a.base,ref,before) if ref else b""
        updates=blocks(raw,previous)
        require(apply(previous,len(raw),updates)==raw)
        changes[k]=(len(raw),updates)
    package=dict(header=base64.b64encode(header).decode("ascii"),changes=changes)
    encoded=zlib.compress(json.dumps(package,separators=(",",":")).encode(),6)
    require(len(encoded)<5000000)
    with a.input.open("xb") as out:
        out.write(encoded)
    print(len(encoded),len(changes),stamp(encoded))


def rebuild(a):
    before=manifest((a.base/"pack.json").read_bytes(),a.before)
    payload=verify(a.input.read_bytes(),a.signature)
    obj=json.loads(zlib.decompress(payload))
    header=base64.b64decode(obj["header"],validate=True)
    after=manifest(header,a.after)
    require(before["model"]=="greet" and before["glyphs"]==after["glyphs"])
    changes=obj["changes"]
    require(set(changes)=={k for k,v in after["files"].items() if before["files"].get(k)!=v})
    dest=a.destination
    dest.mkdir(exist_ok=False)
    for k,v in after["files"].items():
        ref=common(k,before,after)
        previous=source(a.base,ref,before) if ref else b""
        raw=apply(previous,*changes[k]) if k in changes else previous
        path=dest/k
        require(path.resolve().is_relative_to(dest.resolve()))
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as out:
            out.write(verify(raw,v))
        source(dest,k,after)
    with (dest/"pack.json").open("xb") as out:
        out.write(header)
    print("verified",len(after["files"]),a.after)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--before",required=True)
    cli.add_argument("--after",required=True)
    cli.add_argument("--input",type=Path,required=True)
    sub=cli.add_subparsers(dest="action",required=True)
    save=sub.add_parser("create")
    save.add_argument("--source",type=Path,required=True)
    read=sub.add_parser("rebuild")
    read.add_argument("--destination",type=Path,required=True)
    read.add_argument("--signature",required=True)
    args=cli.parse_args()
    (create if args.action=="create" else rebuild)(args)
