"""CANDLEWICK. Frozen replay of the author's own sampled prefixes on CPU.

A measurement process reads synthetic accounts and the emitted pieces.
No target or timing milestone is an input to the network. Frames after
reply onset probe an auxiliary projection outside its supervised use.
"""
import os
import sys
import math
import re
from time import monotonic,sleep
from pathlib import Path
from shutil import disk_usage
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_restore as kit
from foreshadow_restore import train,examiner,w
from foreshadow_cell import ARMS,HEADS
from foreshadow_cases import scene,report,root
from verbclock import occurrences,which

MODES=("common","novel","far")
ROLES=("actor","device","signal")
MARKS=("first","after4","after12","after24","after48",*ROLES,"stem")
POOLS=(tuple(r[0]for r in root.JOBS),tuple(r[0]for r in root.DEVICES),tuple(r[1]for r in root.DEVICES))
BATCH=4


def code():
    return {k:w.digest(Path(__file__).resolve().parent/(k+".py")) for k in
         ("candlewick_trace","foreshadow_cell","foreshadow_cases","foreshadow_read","foreshadow_train",
          "foreshadow_restore","seafold_read","seafold_wire","verbclock","incharacter_cases")}


def space(h):
    start=monotonic()
    while disk_usage(h).free<17*2**30:
        if monotonic()-start>1200:raise ValueError("pause")
        sleep(10)


def positions(tok,sequence):
    ids=[v-8 for v in sequence]
    assert all(0<=n<4088 for n in ids)
    text=tok.decode(ids)
    marks={}
    heard={}
    places={}
    for n in (0,4,12,24,48):marks["after"+str(n)if n else"first"]=n if n<=len(ids) else -1
    for label,pool in zip(ROLES,POOLS,strict=True):
        found=next((x for x in re.finditer(r"[a-z]+",text.lower())if x.group()in pool),None)
        heard[label]=-1 if found is None else pool.index(found.group())
        places[label]=-1 if found is None else found.start()
        marks[label]=-1 if found is None else which(tok,text,ids,found.start())
    marks["stem"]=-1
    if heard["device"]>=0:
        tool=POOLS[1][heard["device"]]
        usage=next(occurrences(text,tool))
        assert usage[0]==places["device"]
        if usage[1]is not None:
            k=which(tok,text,ids,usage[1])
            if 0<=k<marks["device"]:marks["stem"]=k
    assert set(marks)==set(MARKS)
    return marks,heard


def groups(parent,lesson,path):
    book=w.read(parent/"queries.json")
    extra=w.read(lesson/"branches.json")
    proof=w.read(path/"exam.json")["proof"]
    assert proof==w.read(path/"replay.json")["proof"]
    assert w.digest(parent/"queries.json")==proof["inputs"] and w.digest(lesson/"deck.json")==proof["source"]
    for form,d,g in examiner.DIRECT:
        name=examiner.name((form,d,g))
        assert w.digest(path/name)==proof["records"][name]
        value=w.read(path/name)
        raw=(extra if form=="far"else book)[form][d]
        for u in range(12):
            j=u+12*g
            prefix=raw["context"][j]+raw["story"][j]
            assert prefix[:2]==[0,1]and prefix[-2:]==[3,2]and prefix.count(0)==1
            tape=value["story"]["ids"][u]
            written=tape[:tape.index(3)]if 3 in tape else tape
            assert all(8<=x<4096 for x in written)
            yield form,d,j,prefix,written,[a[u]for a in value["forecast"]]


def batch(model,records,tok,serial=False):
    lengths=[len(prefix)+len(written)for _,_,_,prefix,written,_ in records]
    ids=torch.zeros(len(records),max(lengths),dtype=torch.long)
    for k,(_,_,_,prefix,written,_)in enumerate(records):
        ids[k,:lengths[k]]=torch.tensor(prefix+written)
    state=model.initial(len(ids))
    if serial:
        stack=[]
        for j in range(ids.size(1)):
            _,state,z=model.stage(ids[:,j:j+1],state)
            stack.append(z)
        x=torch.cat(stack,1)
    else:
        _,_,x=model.stage(ids,state)
    assert x.isfinite().all() and x.abs().max()<1.0001
    measured=model.intent.teacher(x).float()
    assert measured.isfinite().all()
    heads=[z.double().log_softmax(-1) for z in measured.split(HEADS,dim=-1)]
    result=[]
    for b,(form,d,j,prefix,words,first) in enumerate(records):
        z=scene(form,j,d)
        target=report(z)
        other=report(scene(form,j,d^1))
        assert all(a!=y for a,y in zip(target,other,strict=True))
        points,actual=positions(tok,words)
        at=len(prefix)-1
        entry=dict(form=form,d=d,j=j,pieces=len(words),receipt=root.signature(words),marks=points,actual=actual,
             saved=first,echo=[int(h[b,at].argmax())for h in heads],seen=len(prefix),choices={})
        for key,loc in points.items():
            if loc<0:continue
            read=[]
            for h,a,r in zip(heads[:3],target,other,strict=True):
                p=h[b,at+loc]
                out=int(p.argmax())
                read.append(dict(out=out,truth=a,rival=r,rank=1+int((p>p[a]).sum()),confidence=math.exp(float(p[out])),
                        loss=float(-p[a]),lead=float(p[a]-p[r]),score=math.exp(float(p[a]))))
            entry["choices"][key]=read
        result.append(entry)
    return result,x


def compare(m,records,tok):
    a,x=batch(m,records,tok)
    b,y=batch(m,records,tok,True)
    total=changed=0
    for u,v in zip(a,b,strict=True):
        assert set(u["choices"])==set(v["choices"])
        for mark in u["choices"]:
            for first,second in zip(u["choices"][mark],v["choices"][mark],strict=True):
                total+=1
                changed+=int(first["out"]!=second["out"])
    return dict(valid=total,flips=changed,diff=float((x-y).abs().max()),n=len(records))


@torch.no_grad()
def run(h,i,a,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)and a in ARMS
    assert mode in ("check","run","again")
    space(h)
    start=monotonic()
    parent,lesson,_,dest=kit.paths(h,i)
    info,_=train.source(parent,lesson,"cpu")
    model=examiner.policy(parent,dest,info,"cpu",a)
    source=dest/("author_"+a)
    previous=w.read(source/"loaded.json")
    assert previous["identity"]==w.flat(model)
    alphabet=h/"v2books/edition1/alphabet.json"
    assert w.digest(alphabet)==w.ALPHABET
    tok=Tokenizer.from_file(str(alphabet))
    records=list(groups(parent,lesson,source))
    assert len(records)==288
    check=compare(model,[records[j]for j in (0,142,287)],tok)
    print("prefix parity",i,a,check,round(monotonic()-start,2),flush=True)
    if mode=="check":return
    target=h/("v2candlewick"+a+str(i))
    target.mkdir(exist_ok=True)
    header=dict(seed=i,arm=a,author=previous["identity"],exam=previous["checked"],files=code(),
            batch=BATCH,checkpoint=w.digest(source/"loaded.json"),verification=check,rows={})
    rev=mode=="again"
    order=list(range(0,len(records),BATCH))
    for low in (reversed(order)if rev else order):
        space(h)
        data,_=batch(model,records[low:low+BATCH],tok)
        name="group%03d"%(low//BATCH)
        path=target/(name+".json")
        if rev or path.exists():
            assert w.read(path)==data
            header["rows"][name]=w.digest(path)
        else:header["rows"][name]=w.write(path,data)
        if low%48==0:print(mode,i,a,low,round(monotonic()-start,3),flush=True)
    if rev:assert w.read(target/"run.json")["proof"]==header
    file=target/(mode+".json")
    if file.exists():assert w.read(file)["proof"]==header
    else:w.write(file,dict(proof=header,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
