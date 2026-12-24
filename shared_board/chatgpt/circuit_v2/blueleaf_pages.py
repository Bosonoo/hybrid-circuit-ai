"""BLUELEAF. Local token ledger. No source records or token arrays for publication."""
import gzip
import json
import re
import sys
import hashlib
import shutil
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_stream as src

ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
PAD=256
# The common instruction header contains no problem facts. Preserve other
# meaningful instructions in the context, without access to any device.
NEUTRAL="You are a helpful and harmless assistant.\n\nYou are not allowed to use any tools."


def gate(home):
    alpha=home/"v2books/edition1/alphabet.json"
    assert src.digest(alpha)==ALPHABET
    t=Tokenizer.from_file(str(alpha))
    assert t.get_vocab_size()==4088
    q=home/"v2seafoldcourse1/queries.json"
    assert src.digest(q)==src.release(q.parent/"manifest.json")["data"][q.name]
    legal=src.release(q)["legal"]
    assert len(legal)==4096 and legal[3] and not any(legal[j]for j in (0,1,2,4,5,6,7))
    return t,legal


def ph(x):
    return hashlib.sha256(x).digest()


def family(q):
    # Withhold full question families. Remove digit variation and punctuation,
    # hash the opening turn. Later simulated follow-ups share this split.
    s=" ".join(re.findall(r"[a-z]+",q.lower()))
    return ph(b"blueleaf-family0/"+s.encode())[:16]


def portion(f):
    j=int.from_bytes(f[:4],"little") % 100
    return 2 if j<3 else 1 if j<6 else 0


def encode(seq,t,legal):
    if len(seq)<3 or len(seq)%2==0:return "format",None
    system=seq[0]
    if system and system!=NEUTRAL:
        # Unknown chat wrappers may carry hidden requirements. Do not make
        # them into person text or silently delete a task instruction.
        return "nonstandard_system",None
    msgs=seq[1:]
    x=[0]
    for j,s in enumerate(msgs):
        a=t.encode(s).ids
        if not a or t.decode(a)!=s:return "round_trip",None
        if any(not legal[u+8]for u in a):return "alphabet_mask",None
        x.append(1+j%2)
        start=len(x)-1
        x.extend(8+u for u in a)
        x.append(3)
    # start is the marker preceding the final reply. Earlier assistant pieces
    # are visible history in the input but are never predicted for loss.
    assert x[start]==2 and x[-1]==3 and start+1<len(x)-1
    return "eligible",(np.asarray(x,dtype="<u2"),start)


def rootdir(root,split):
    return src.private(root)/("bpe_"+split)


def manifest(root,split):
    dest=rootdir(root,split)
    m=src.release(dest/"ready.json")
    assert m["program"]==src.digest(Path(__file__))
    assert m["revision"]==src.REV and m["alphabet"]==ALPHABET
    assert m["verified"]==src.digest(Path(root)/split/"verified.json")
    assert m["sha"]==src.FILES[split][1]
    assert m["table"]==src.digest(dest/"table.bin")
    assert m["pieces"]==src.digest(dest/"tokens.bin")
    assert m["rows"]*WIDTH*8==(dest/"table.bin").stat().st_size
    return m


# Private row fields • original zero-based row, start, size, last response
# marker, number of turns, subset, family digest halves, content digest halves.
WIDTH=10


def reserve(root):
    if (shutil.disk_usage(root).free<17*2**30 or
        sum(f.stat().st_size for f in Path(root).rglob("*")if f.is_file())>src.LIMIT-128*2**20):
        raise ArithmeticError("capacity")


def records(out):
    return np.memmap(out/"table.bin",dtype="<u8",mode="r").reshape((-1,WIDTH))


def bank(out):
    return np.memmap(out/"tokens.bin",dtype="<u2",mode="r")


def tokens(root,home,split):
    check=src.verified(root,split)
    out=rootdir(root,split)
    out.mkdir(exist_ok=True)
    receipt=out/"ready.json"
    if receipt.is_file():
        print("rechecked",manifest(root,split)["rows"])
        return
    t,mask=gate(home)
    index=0
    seen=set()
    stats=Counter()
    pages=[]
    folds=[Counter()for _ in range(3)]
    lengths=Counter()
    source=Path(root)/split
    occupied=0
    last=-1
    with (out/"tokens.tmp").open("wb")as store,(out/"table.tmp").open("wb")as log:
        for j in range(len(check["pieces"])):
            p=source/f"{j:04}.gz"
            reserve(root)
            before=stats.copy()
            with gzip.open(p,"rb") as f:
                for row in f:
                    num,seq=json.loads(row)
                    assert last<num<check["rows"]
                    last=num
                    key=family(seq[1])
                    fold=portion(key)
                    tag,pair=encode(seq,t,mask)
                    if tag!="eligible":
                        stats[tag]+=1
                        continue
                    x,start=pair
                    fingerprint=ph(x.tobytes())[:16]
                    if fingerprint in seen:
                        stats["identical"]+=1
                        continue
                    seen.add(fingerprint)
                    size=len(x)
                    target=size-start-1
                    turns=len(seq)//2
                    stats["eligible"]+=1
                    bits=np.frombuffer(key+fingerprint,dtype="<u8")
                    log.write(np.array([num,occupied,size,start,turns,fold,*bits],dtype="<u8").tobytes())
                    occupied+=size
                    store.write(x.tobytes())
                    lengths[str((size-1)//PAD+1)]+=1
                    folds[fold].update({"visits":1,"tokens":size,"taught_if_used":target,"multi":int(turns>1),
                                        "short":int(size<=PAD),"fits512":int(size<=512),
                                        "fits1024":int(size<=1024),"long":int(size>2048)})
                    index+=1
            delta=stats-before
            assert sum(delta.values())==src.release(p.with_suffix(".json"))["counts"].get("accepted",0)
            pages.append(dict(delta))
            print(split,j,index,occupied,flush=True)
    assert sum(stats.values())==check["counts"]["accepted"]
    assert index==len(seen)
    for file in ("table","tokens"):
        (out/(file+".tmp")).replace(out/(file+".bin"))
    if index:
        rows=records(out)
        a=bank(out)
        assert len(rows)==index and len(a)==occupied
        assert np.array_equal(np.cumsum(rows[:,2]),rows[:,1]+rows[:,2])
        assert (a[rows[:,1]]==0).all()and(a[rows[:,1]+rows[:,2]-1]==3).all()
        assert (a[rows[:,1]+rows[:,3]]==2).all()
    src.saved(receipt,dict(rows=index,verified=src.digest(source/"verified.json"),
                           revision=src.REV,sha=src.FILES[split][1],alphabet=ALPHABET,
                           program=src.digest(Path(__file__)),table=src.digest(out/"table.bin"),
                           pieces=src.digest(out/"tokens.bin"),steps=pages,count=dict(stats),
                           parts=[dict(p)for p in folds],windows=dict(lengths)))
    z=manifest(root,split)
    print("verified",z["rows"],z["count"],z["parts"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==4
    assert sys.argv[3]in src.FILES
    tokens(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
