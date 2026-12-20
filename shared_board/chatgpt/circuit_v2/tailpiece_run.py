"""TAILPIECE free generation. Both test families use frozen direct language currents."""
from pathlib import Path
import argparse
from hashlib import sha256
import time
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest,signature,atomic
from tailpiece_audit import freeze
from tailpiece_cases import (TREAT,COURSE,ARMS,COUNT,stories,FORK,ASK,QUERIES,CAP,STORY,
                             FILLER,check,T)
from quarto_cases import subjects,ask,ENDS,BRANCH,LIMIT
from quarto_run import restore,folder,setup,save
from ribbon_port import initialize
from daybook_cell import sample,TEMPERATURE
from ligaturer_cell import Selective
from ligature_cell import GAIN,SEED,WIDTH,VALUE,COUPLING,THRESHOLD
from galley_run import replay,state_distance,codes

HELD="b38f53c2fbefbf36c9fcc8cdfe4e8ea682cc7f2314adcc50614b5a33b2dee2b6"
HISTORY=("wait","gave","draft","item",*(x+"_"+y for x in BRANCH for y in ENDS))


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in (
       "tailpiece_cases","tailpiece_audit","tailpiece_run","ligature_cell","ligaturer_cell",
       "quarto_run","quarto_cases","ribbon_port","daybook_cell","satchel_cases","spindle_cases")}


def where(root,f,i,c):
    return root/("v2tailpiece"+c+f+str(i))


def spec(origin,screen,audit):
    assert audit["examples"]==HELD and STORY==LIMIT and T==TEMPERATURE
    return dict(old=signature(origin),references=[digest(screen/("case"+str(j)+".json")) for j in range(4)],
       fresh=HELD,audit=signature(audit),modes=list(TREAT),temp=T,shots=COUNT,short=CAP,
       long=STORY,hashes=source(),key=WIDTH,value=VALUE,seed=SEED,threshold=THRESHOLD,
       coupling=COUPLING,gain=GAIN)


def pack_private(path,record,body):
    data=json.dumps(body,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode("ascii")
    p=path.with_suffix(".private")
    if p.exists():
        assert p.read_bytes()==data
    else:
        atomic(p,lambda f:f.write_bytes(data))
    store(path,dict(**record,private=sha256(data).hexdigest()))


def inspect(path,stamp):
    if not path.exists():
        return False
    u=json.loads(path.read_bytes())
    assert u["settings"]==stamp and u["private"]==digest(path.with_suffix(".private"))
    return True


def choose(net,mode):
    net.choose("select" if mode=="muted" else mode)
    if mode=="muted":
        net.mode="muted"


def consume(reader,port,text):
    units=port.encode(codes(text))
    assert list(units)==list(reader.tokens(text))
    return [1,*units,3]


def sealed(state):
    return state[-1][0]


def respond(pair,prior,message,cap):
    # Same teacher-free stepping and random draw as the earlier direct visit.
    reader,port=pair
    net=reader.net
    live,rng=prior
    seq=[*consume(reader,port,message),2]
    if live is None:
        value,live=net(torch.tensor([[0,*seq]]))
    else:
        for c in seq:
            value,live=net(torch.tensor([[c]]),live)
    before=sealed(live).clone()
    assert not live[-1][1].any()
    emitted=[]
    blocked=0
    for j in range(cap):
        raw=value[0,-1]
        k,rng=sample(raw,rng,port.mask)
        if not j:
            first=k
        blocked+=int(not bool(port.mask[raw.argmax()]))
        value,after=net(torch.tensor([[k]]),live)
        if j==0:
            y,later=net(torch.tensor([[k]]),replay(live))
            assert state_distance(after,later)==0 and torch.equal(value,y)
        live=after
        if k==3:
            break
        emitted.append(k)
    assert torch.equal(sealed(live),before)
    msg=reader.decode(emitted)
    assert msg.isascii() and all(c=="\n" or 32<=ord(c)<127 for c in msg)
    done=int(k==3)
    detail=dict(draws=j+1,submitted=done,blocked=blocked,exhausted=1-done,clean=done,
           text=sha256(msg.encode()).hexdigest(),ink=len(msg))
    return (live,rng),msg,detail,first


def session(pair,seed,d):
    out={}
    def step(label,prior=None):
        if prior is None:
            prior=(None,initialize(seed))
        next_state,msg,info,lead=respond(pair,prior,ask(d,label)["prompt"],STORY)
        out[label]=dict(content=msg,metrics=info,first=lead)
        return next_state if info["clean"] else None
    step("wait")
    step("gave")
    status=step("draft")
    if status is not None:
        status=step("item",status)
    if status is not None:
        for k in BRANCH:
            v=replay(status)
            for name in ENDS:
                v=step(k+"_"+name,v)
                if v is None:
                    break
    return out


def compare(out,file):
    old=json.loads(file.read_bytes())
    archive=file.with_suffix(".private")
    assert digest(archive)==old["control"]
    before=json.loads(archive.read_bytes())
    rows={r["stage"]:r for r in old["rows"]}
    assert set(out)==set(before)
    for label,v in out.items():
        assert v["content"]==before[label] and v["metrics"]==rows[label]["control"]
    return len(before)


def article(pair,dest,screen,meta,seed,case,mode):
    j=case["i"]
    p=dest/(mode+str(j)+".json")
    if inspect(p,meta):
        return
    now=time.monotonic()
    choose(pair[0].net,mode)
    data=session(pair,seed,case)
    checked=0
    if mode=="muted":
        checked=compare(data,screen/("case"+str(j)+".json"))
    else:
        ref=json.loads((dest/("muted"+str(j)+".private")).read_bytes())
        for k in ("wait","gave","draft"):
            assert data[k]["first"]==ref[k]["first"]
    info=dict(mode=mode,number=j,settings=meta,repeated=checked,turns=len(data),
          seconds=time.monotonic()-now,lengths={k:r["metrics"]["draws"] for k,r in data.items()})
    pack_private(p,info,data)
    print(mode,j,info["turns"],info["lengths"]["draft"],round(info["seconds"],1),flush=True)


def apply(net,inputs,old=None):
    """Group by equal length after a fork, with no padding transition on live states."""
    if old is None:
        m=max(map(len,inputs))
        batch=torch.tensor([[0]*(m-len(u))+u for u in inputs])
        return net(batch)[1]
    b=len(inputs)
    nxt=tuple(tuple(torch.zeros_like(x) for x in part) for part in old)
    for n in sorted(set(map(len,inputs))):
        indices=torch.tensor([j for j,s in enumerate(inputs) if len(s)==n])
        archive=tuple(tuple(t[indices] for t in part) for part in old)
        _,result=net(torch.tensor([inputs[j] for j in indices.tolist()]),archive)
        for src,dst in zip(result,nxt,strict=True):
            for a,v in zip(src,dst,strict=True):
                v[indices]=a
    return nxt


def inquiry(pair,old,question,seed):
    reader,port=pair
    net=reader.net
    n=sealed(old).shape[0]
    seq=torch.tensor([[*consume(reader,port,question),2]]).expand(n,-1).contiguous()
    value,st=net(seq,old)
    before=sealed(st).clone()
    assert not st[-1][1].any()
    rng=initialize(seed)
    items=[[] for _ in range(n)]
    stop=[False]*n
    first=[]
    for j in range(CAP):
        selected=[]
        next_rng=None
        for k,row in enumerate(value[:,-1]):
            if stop[k]:
                selected.append(3)
                continue
            code,updated=sample(row,rng,port.mask)
            if next_rng is not None:
                assert torch.equal(next_rng,updated)
            next_rng=updated
            selected.append(code)
            if code==3:
                stop[k]=True
            else:
                items[k].append(code)
        if not j:
            first=selected
        rng=next_rng
        y=torch.tensor(selected)[:,None]
        after,z=net(y,st)
        if not j:
            a,u=net(y,replay(st))
            assert torch.equal(a,after) and state_distance(z,u)==0.
        value,st=after,z
        if all(stop):
            break
    assert torch.equal(sealed(st),before)
    return [dict(text=reader.decode(w),stop=int(end),pieces=len(w)+int(end),first=k)
             for w,end,k in zip(items,stop,first,strict=True)]


def fresh(pair,dest,meta,seed,rows,mode):
    file=dest/("fresh_"+mode+".json")
    if inspect(file,meta):
        return
    start=time.monotonic()
    reader,port=pair
    choose(reader.net,mode)
    filler=consume(reader,port,FILLER)
    initial=[[0,*consume(reader,port,d["fact"]),*filler] for d in rows]
    common=apply(reader.net,initial)
    original=sealed(common).clone()
    payload={}
    for j,k in enumerate(FORK):
        variant=apply(reader.net,[consume(reader,port,d["versions"][j]["follow"]) for d in rows],replay(common))
        for label,question in zip(ASK,QUERIES,strict=True):
            payload[k+"_"+label]=inquiry(pair,replay(variant),question,seed)
        assert torch.equal(sealed(common),original)
    if mode!="muted":
        ref=json.loads((dest/"fresh_muted.private").read_bytes())
        for k,v in payload.items():
            assert [r["first"] for r in v]==[r["first"] for r in ref[k]]
    record=dict(mode=mode,settings=meta,cases=len(rows),questions=len(payload),
                 seconds=time.monotonic()-start)
    pack_private(file,record,payload)
    print("fresh",mode,round(record["seconds"],1),flush=True)


@torch.inference_mode()
def run(root,f,i,c,portion):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit,pool=freeze(root)
    assert audit==json.loads((root/"v2tailpieceaudit/result.json").read_bytes())
    pair,actor,_,identity=restore(root,f,i,c,"live")
    screen=folder(root,f,i,c,"live")
    cfg=setup(root,f,i,c,"live",identity)
    assert cfg==json.loads((screen/"settings.json").read_bytes())
    spec0=spec(cfg,screen,audit)
    destination=where(root,f,i,c)
    destination.mkdir(exist_ok=True)
    save(destination/"settings.json",spec0)
    proof=signature(spec0)
    reader,port=pair
    assert check(reader.codec)==audit_deck_hash()
    reader.net=Selective(reader.net,reader.codec).eval().requires_grad_(False)
    if portion in ("all","fresh"):
        for name in TREAT:
            fresh(pair,destination,proof,i,list(stories(pool)),name)
    if portion in ("all","story"):
        for j in (3,1,2,0):
            case=list(subjects())[j]
            for name in TREAT:
                article(pair,destination,screen,proof,i,case,name)
    files=[q+"_"+v for q in ("fresh",) for v in TREAT]+[v+str(j) for j in range(4) for v in TREAT]
    if all((destination/(k+".json")).is_file() for k in files):
        info=dict(settings=proof,replies={k:digest(destination/(k+".json")) for k in files})
        save(destination/"result.json",info)


def audit_deck_hash():
    from tailpiece_audit import LOCK
    return LOCK


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("course",choices=COURSE)
    p.add_argument("portion",choices=("all","fresh","story"))
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.course,a.portion)
