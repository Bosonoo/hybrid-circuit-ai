"""One supervised local pulse from practice messages. All other weights locked."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import accord_exam as ae
import assembly
import checkpoint as ck
from contract import Config
import doubt as d
from fit_mature import parent_check
from join_union import neutral
import preface_exam as pe
import release
import six_test as six
import thread_world as w
from trainer import now
from visit_full import write,fp


def more_properties():
    """Unfamiliar spellings, independent of every test name and generator."""
    import random
    import string
    held={"name","size","height","colour","job","age","birthday","weight"}
    g=random.Random(22910069)
    words=[]
    for length in range(3,10):
        for _ in range(16):
            while True:
                s="".join(g.choice(string.ascii_lowercase) for _ in range(length))
                if s not in held and s not in words:
                    words.append(s)
                    break
    return tuple(words)


def curriculum(varied=False):
    messages={}
    def put(line,code):
        assert messages.setdefault(line,code)==code
    other=2*d.K
    for role,size,names,lessons in w.course():
        for pairs,kind in lessons:
            for inp,out in pairs:
                put("Q: "+inp,w.ROLES.index(role) if kind==1 else other)
                put("A: "+out,other)
    starters=["What is my ","Tell me my ","Do you know my ","What was my "]
    attributes=("name","height","size","colour","job")
    if varied:
        attributes+=more_properties()
    for k,role in enumerate(w.ROLES):
        for start in starters:
            end="." if start.startswith("Tell") else "?"
            for attribute in attributes:
                put("Q: "+start+role+"'s "+attribute+end,k if attribute=="name" else k+d.K)
    put("A: "+pe.UNKNOWN,other)
    return sorted(messages.items())


def samples(items,code):
    dw=release.legacy().dw
    labels=torch.tensor([k for s,k in items])
    traces=torch.zeros(len(items),d.p.z.FEATURES)
    for size in sorted({len(s) for s,k in items}):
        ids=[i for i,(s,k) in enumerate(items) if len(s)==size]
        x=torch.tensor([dw.encode(items[i][0]).tolist() for i in ids],dtype=torch.long)
        assert x.ne(0).all()
        traces[ids]=d.p.z.charge(traces[ids],x,code.detach(),True)[:,-1]
    return traces,labels


def learn(head,samples,seed):
    x,y=samples
    choices=[(y==i).nonzero().flatten() for i in range(d.CLASSES)]
    assert all(len(ids)>0 for ids in choices)
    g=torch.Generator().manual_seed(22680041+seed)
    opt=torch.optim.Adam([v for v in head.parameters() if v.requires_grad],lr=.003)
    history=[]
    for step in range(1,301):
        batch=torch.cat([r[torch.randint(len(r),(8,),generator=g)] for r in choices])
        opt.zero_grad(set_to_none=True)
        z=head.logits(x[batch])
        loss=F.cross_entropy(z,y[batch])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%25==0:
            history.append(dict(update=step,loss=float(loss.detach()),norm=float(norm)))
    with torch.no_grad():
        # Every negative teaching example has the same initial character.
        # Use the label marginal just for this single symbol.
        dw=release.legacy().dw
        first=dw.encode(pe.UNKNOWN)[0]
        counts=F.one_hot(torch.full((int((y<2*d.K).sum()),),int(first)),d.p.t.VOCAB)
        head.first.copy_(counts.float().mean(0))
        probs=head.logits(x).softmax(1)
        return dict(trace=history,classes=[len(r) for r in choices],n=len(x),
                    right=int((probs.argmax(1)==y).sum()),sure=int((probs.max(1).values>=.95).sum()),
                    first=int(first))


def old(state):
    q=state.charges
    assert q.lkey.shape[1]==d.p.WIDTH+d.K+1 and not q.lkey[:,-1].any()
    return state._replace(charges=q._replace(lkey=q.lkey[:,:-1]))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    parent=parent_check(a.checkpoint,"tether.json")
    net,archive=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is d.t.Tether and seed==parent["seed"]
    cfg=replace(Config(**archive["config"]),stage="rehearse_doubt")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    items=curriculum(a.varied)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,source=parent["sha256"],parent=a.checkpoint,
              teacher=six.fingerprint(items),origin=22680041+seed,lr=.003,classes=d.CLASSES,
              per_class=8,clip=1.,updates=300,device="cpu",os_input=False,usd=0.,extra=d.DIM)
    if a.varied:
        meta.update(properties=112,word_seed=22910069)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,items=items))
    start=time.perf_counter()
    torch.manual_seed(meta["origin"])
    head=d.Evidence()
    study=learn(head,samples(items,net.core.code),seed)
    seconds=time.perf_counter()-start
    params=dict(archive["model"])
    added={"core.evidence."+k:v for k,v in head.state_dict().items()}
    assert sum(v.numel() for v in added.values())==d.DIM and not params.keys()&added.keys()
    params.update(added)
    label=write(folder,"doubt",dict(archive,model=params,config=asdict(cfg),stamp=cfg.stamp(),
                                    assembly=meta,sources=src))
    test,result=assembly.load(label,"cpu")
    assert type(test) is d.Doubt and result["assembly"]==meta
    assert ck.differences(test.state_dict(),params)==0.
    with torch.no_grad():
        dim=test.dimensions(test.initial(1))
        prior=parent["dimensions"]
        assert dim["additions"]-prior["additions"]==d.DIM
        assert sum(dim["state"].values())-sum(prior["state"].values())==1
        base=net.initial(2)
        after=test.initial(2)
        gap=ck.differences(base,old(after))
        for _ in range(2):
            obs=neutral(base)
            x,base,u=net.tick(obs,base)
            y,after,v=test.tick(obs,after)
            gap=max(gap,ck.differences((x,base,u),(y,old(after),v)))
        assert gap==0.
        ck.record(folder/"doubt.json",dict(**meta,verified=True,checkpoint=label,sha256=fp(label),
                 seconds=seconds,dimensions=dim,neutral=gap,fit=study))
        fixture=ae.fixtures(test,seed,a.checkpoint)
        ck.record(folder/"fixture.json",fixture)
        print(seed,round(seconds,2),study["right"],study["n"],study["trace"][-1],
              "old",sum(r["said"]==r["wanted"] for r in fixture),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--varied",action="store_true")
    run(cli.parse_args())
