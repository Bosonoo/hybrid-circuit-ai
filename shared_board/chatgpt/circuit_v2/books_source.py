"""Public text only. Verify files before use. No Hub credentials or remote code."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from urllib.request import Request,urlopen
from urllib.parse import urlparse


HOME=Path(os.environ.get("CIRCUIT_V2_HOME",Path.home()/"Documents/data/hybrid-circuit-v2")).resolve()
if HOME==Path(__file__).resolve().parent or HOME.is_relative_to(Path(__file__).resolve().parents[3]):
    raise ValueError("Use a private location outside Git")
DATA=HOME/"v2books"
STORY="roneneldan/TinyStories","f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
CHAT="HuggingFaceTB/smol-smoltalk","f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SOURCES={
  "chat0":(CHAT,"data/train-00000-of-00004.parquet",229710350,"498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856"),
  "sample":(STORY,"TinyStoriesV2-GPT4-valid.txt",22502601,"6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"),
  "chatdev":(CHAT,"data/test-00000-of-00001.parquet",48177022,"be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a"),
  "fiction":(STORY,"TinyStoriesV2-GPT4-train.txt",2227753162,"6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443"),
  "chat1":(CHAT,"data/train-00001-of-00004.parquet",230298184,"5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6"),
  "chat2":(CHAT,"data/train-00002-of-00004.parquet",230587255,"aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7"),
  "chat3":(CHAT,"data/train-00003-of-00004.parquet",231879938,"c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db"),
}


def fingerprint(p):
    h=sha256()
    with p.open("rb") as f:
        for blob in iter(lambda:f.read(4<<20),b""):
            h.update(blob)
    return h.hexdigest()


def location(name):
    return DATA/(name+Path(SOURCES[name][1]).suffix)


def check(name):
    p=location(name)
    if p.is_symlink() or p.stat().st_size!=SOURCES[name][2] or fingerprint(p)!=SOURCES[name][3]:
        raise ValueError("Unverified input "+name)
    return p


def receive(name):
    DATA.mkdir(exist_ok=True)
    if DATA.is_symlink() or DATA.resolve().parent!=HOME:
        raise ValueError("Source directory")
    target=location(name)
    if target.exists():
        return check(name)
    temp=target.with_suffix(".part")
    if temp.is_symlink():
        raise ValueError("Unexpected link")
    (repo,revision),key,n,digest=SOURCES[name]
    start=time.monotonic()
    for attempt in range(6):
        offset=temp.stat().st_size if temp.exists() else 0
        if offset>=n:
            break
        url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{key}?download=true"
        headers={"User-Agent":"HybridCircuitResearch/2","Accept-Encoding":"identity"}
        if offset:
            headers["Range"]=f"bytes={offset}-"
        req=Request(url,headers=headers)
        try:
            with urlopen(req,timeout=90) as r:
                address=urlparse(r.geturl())
                if address.scheme!="https" or not any(address.hostname==domain or address.hostname.endswith("."+domain)
                                     for domain in ("hf.co","huggingface.co","xethub.hf.co")):
                    raise ValueError("Unexpected public data host")
                if offset and (r.status!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {offset}-")):
                    raise ValueError("Range not supported")
                with temp.open("ab" if offset else "xb") as out:
                    while True:
                        b=r.read(1<<20)
                        if not b:
                            break
                        if out.tell()+len(b)>n:
                            raise ValueError("Source larger than manifest")
                        out.write(b)
            if temp.stat().st_size==n:
                break
        except (OSError,TimeoutError) as e:
            print(name,"retry",attempt,type(e).__name__,getattr(e,"code",None),flush=True)
            time.sleep(2**attempt)
    if not temp.exists() or temp.stat().st_size!=n or fingerprint(temp)!=digest:
        raise RuntimeError("Incomplete or incorrectly signed data for "+name)
    if target.exists():
        raise FileExistsError(name)
    temp.rename(target)
    print(name,n,round(time.monotonic()-start,2),digest,flush=True)
    return target


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("keys",choices=list(SOURCES),nargs="+")
    for key in cli.parse_args().keys:
        receive(key)
