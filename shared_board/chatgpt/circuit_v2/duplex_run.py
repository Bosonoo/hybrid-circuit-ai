"""DUPLEX. CPU spelling contacts, matched questions, physical source exchange and blind replay."""
from pathlib import Path
import sys
import time
import json
import os
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplex_cases as c
import duplex_cell as cell
from book_train import store,signature,digest,atomic
import scriptorium_play as book

LOCK="306a0c627499957eea66a1e4badd4b1e5bc46e670632131c74b3e13011c2251a"
CODE=("duplex_cases","duplex_cell","duplex_run","inset_cell","scriptorium_play",
       "scriptorium_cases","scriptorium_fit","book_train","wholeword_cell")


def folder(h,a,i,kind):
    return h/("v2duplex"+kind+a+str(i))


def read(p):
    return json.loads(p.read_bytes())


def put(p,v,verify=False):
    if not verify and not p.exists():
        store(p,v)
    assert read(p)==v,p.name
    return digest(p)


def asarray(x):
    return x.detach().contiguous().cpu().numpy()


def checksum(net):
    h=sha256()
    for k,t in net.state_dict().items():
        h.update(k.encode())
        h.update(asarray(t).tobytes())
    return h.hexdigest()


def codes():
    return {x:digest(Path(__file__).with_name(x+".py")) for x in CODE}


def randseed(i):
    return c.SALT+4771*i


def fresh(kind,i):
    torch.manual_seed(randseed(i))
    return cell.Filter(kind)


def schedule(i):
    gen=torch.Generator().manual_seed(c.SALT+691*i)
    p=torch.arange(c.LEARN)
    pairs=torch.cat([p[torch.randperm(c.LEARN,generator=gen)] for _ in range(4)])
    b=(pairs[:,None]*2+torch.tensor([0,1])[None]).reshape(c.UPDATES,-1)
    assert b.shape==(c.UPDATES,c.BATCH//6)
    assert torch.equal(b.flatten().bincount(),torch.full((c.LEARN*2,),4,dtype=torch.long))
    return b


def config(a,i,kind,src):
    assert c.check()==LOCK and i in (1,2,3)
    assert kind=="local" or (kind=="gru" and a=="barebriefbase")
    net=fresh(kind,i)
    size=cell.units(net)
    assert abs(size-15956)/15956<.015
    return dict(actor=a,seed=i,kind=kind,code=codes(),inputs=src,initial=checksum(net),weights=size,
       lock=LOCK,mask=randseed(i),rate=.003,clip=1.,loss="complementary_mean_square",
       schedule=sha256(asarray(schedule(i)).tobytes()).hexdigest(),steps=c.UPDATES,
       batch=c.BATCH,streams=2,words=cell.SPAN,contacts=cell.ROWS*cell.TOTAL,
       maxpieces=cell.DIGITS,engine=str(torch.__version__))


def prepare(pins,records):
    cache={}
    def field(text):
        if text not in cache:
            cache[text]=pins.encode(cell.ascii_light(text))
        return cache[text]
    rows=[cell.sheets([field(r[side]) for r in records]) for side in c.ORDER]
    q=torch.stack([field(t).x for r in records for t in r["asks"]]).view(len(records),6,cell.ROWS,-1)
    correct=torch.zeros(len(records),6,cell.DIGITS,dtype=torch.long)
    for j,r in enumerate(records):
        for k,x in enumerate(r["targets"]):
            ids=pins.lexeme(cell.ascii_light(x))+[3]
            assert len(ids)<=cell.DIGITS
            correct[j,k,:len(ids)]=torch.tensor(ids)
    sham=torch.tensor([r["sham"] for r in records],dtype=torch.float32)
    return rows,q,correct,sham


def take(bundle,ids):
    page,q,y,sh=bundle
    return [cell.Sheet(x[ids],pieces[ids]) for x,pieces in page],q[ids],y[ids],sh[ids]


def train(p,cfg,mode,bundle):
    net=fresh(cfg["kind"],cfg["seed"])
    assert cfg["initial"]==checksum(net)
    optimizer=torch.optim.Adam(net.parameters(),lr=cfg["rate"])
    ids=schedule(cfg["seed"])
    samples=[]
    t=time.monotonic()
    # All modes see the very same input sequence, in the same update order.
    for step,order in enumerate(ids,1):
        pair,q,labels,sham=take(bundle,order)
        optimizer.zero_grad(set_to_none=True)
        b=net.load_pair(pair,cell.phase(mode,sham))
        loss=cell.cost(net,net.hear(b,q),labels)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
        optimizer.step()
        if step in (1,2) or step%64==0:
            samples.append(dict(step=step,loss=round(loss.item(),8),norm=round(grad.item(),8)))
    dest=p/(mode+".pt")
    if not dest.exists():
        atomic(dest,lambda f:torch.save(net.state_dict(),f))
    trained=checksum(net)
    assert trained!=cfg["initial"]
    copy=fresh(cfg["kind"],cfg["seed"])
    copy.load_state_dict(torch.load(dest,weights_only=True,map_location="cpu"))
    assert checksum(copy)==trained
    item=dict(settings=signature(cfg),mode=mode,samples=samples,file=digest(dest),flat=trained)
    if not (p/(mode+".json")).is_file():
        item["seconds"]=round(time.monotonic()-t,4)
        store(p/(mode+".json"),item)
    return item


def restored(p,cfg,mode):
    if mode in ("off","cross"):
        mode="signed"
    meta=read(p/(mode+".json"))
    assert meta["settings"]==signature(cfg) and meta["mode"]==mode
    path=p/(mode+".pt")
    assert meta["file"]==digest(path)
    net=fresh(cfg["kind"],cfg["seed"])
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    assert checksum(net)==meta["flat"] and meta["samples"][-1]["step"]==cfg["steps"]
    return net.eval().requires_grad_(False)


@torch.no_grad()
def results(net,bundle,mode):
    parts=[]
    for ids in torch.arange(len(bundle[1])).split(8):
        pair,q,labels,sham=take(bundle,ids)
        bank=net.load_pair(pair,cell.phase(mode,sham))
        saved=bank.clone()
        stats=cell.report(net,bank,q,labels)
        assert torch.equal(bank,saved)
        parts.append(stats)
    return {k:torch.cat([row[k] for row in parts]).int().tolist() for k in parts[0]}


def summarize(tables):
    scores={}
    for arm,data in tables.items():
        hits=np.asarray(data["exact"])
        assert hits.shape==(c.TEST*2,6)
        good=hits.reshape(-1,12).all(1)
        side=np.asarray(data["side"])
        pairs=[int(v) for v in good]
        scores[arm]=dict(n=len(good),both=sum(pairs),one=int(hits.all(1).sum()),answers=int(hits.sum()),
              ties=int(np.sum(data["tie"])),source=int(side.sum()),wrong_from_other=int(np.sum(data["opposite"])),
              **{k:int(hits[:,j].sum()) for j,k in enumerate(c.PAIRKEYS)})
    use=np.asarray(tables["signed"]["exact"]).astype(bool)
    opposite=np.asarray(tables["cross"]["opposite"]).astype(bool)
    flipped=int((opposite&use).sum())
    s=scores["signed"]
    valid=int(min(s[k] for k in c.PAIRKEYS)>=.8*2*c.TEST and s["answers"]<=2*flipped and
              s["both"]>=12+max(scores[x]["both"] for x in ("plain","scramble")))
    return dict(score=scores,transferred=flipped,eligible=int(use.sum()),gate=valid)


def examine(p,cfg,pins):
    models={k:restored(p,cfg,k) for k in c.MODES}
    checks={}
    for name in c.SETS:
        dataset=prepare(pins,c.build(name))
        tables={k:results(models.get(k,models["signed"]),dataset,k) for k in c.ARMS}
        summary=summarize(tables)
        count=summary["score"]["signed"]["both"]
        threshold=36 if name=="regular" else 24
        checks[name]=dict(**summary,qualified=int(summary["gate"] and count>=threshold))
        put(p/(name+"_items.json"),dict(lock=cfg["lock"],config=signature(cfg),panel=name,modes=tables))
        print(name,[summary["score"][k]["both"] for k in c.ARMS],
              summary["eligible"],summary["transferred"],flush=True)
    return dict(settings=signature(cfg),scores=checks,
               passed=int(all(checks[k]["qualified"] for k in ("regular","wording","frame","both"))),
               fits={m:digest(p/(m+".json")) for m in c.MODES},
               evaluations={k:digest(p/(k+"_items.json")) for k in c.SETS})


def run(h,a,i,kind,restart):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reader,port,source=book.inherited(h,a,i,"open")
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    cfg=config(a,i,kind,source)
    p=folder(h,a,i,kind)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,restart)
    if not restart:
        x=prepare(pins,c.build("practice"))
        for mode in c.MODES if i%2 else c.MODES[::-1]:
            if not (p/(mode+".json")).exists():
                r=train(p,cfg,mode,x)
                print(mode,r["samples"][-1]["loss"],r["seconds"],flush=True)
        del x
    else:
        assert (p/"result.json").is_file()
        assert all((p/(k+"_items.json")).is_file() for k in c.SETS)
    summary=examine(p,cfg,pins)
    done=put(p/"result.json",summary,restart)
    if restart:
        put(p/"restart.json",dict(result=done,verified=1))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
