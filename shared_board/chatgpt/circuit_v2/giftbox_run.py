"""GIFTBOX. One author, self-written colour, simulated page, later event and its consequences."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import portage_play as pt
import giftbox_cases as task
import giftbox_grade as grade
import marginalia_run as page
import marginaliar_release as revised
from marginalia_run import (library,read,private,store,digest,fingerprint,decode_batch,ask,N,DRAWS)
from book_train import atomic

LOCK="f17db99a17392975fa0fe0b97777499a347b9f51e1886ac9ee41221212704df2"
FILES=("giftbox_cases","giftbox_run","giftbox_grade","portage_play","portage_fit","portage_cases",
       "violin_run","autograph_play","marginalia_cell","marginalia_run","marginaliar_release",
       "selfname_run","inset_body","inset_cell","polarity_cell","turnback_page","foldback_run",
       "refrain_run","book_reply","longview_cell")
SELECTION=task.CHECK
PHASES=("free","free_restart","given","given_restart")


def folder(h,a,i,k):
    return h/("v2giftbox"+k+a+str(i))


def metadata(h,a,i,k):
    assert task.lock()==LOCK and task.N==N and tuple(DRAWS)==task.DRAWS and library.TEMP==.8
    v=page.folder(h,a,i)
    config=page.design(h,a,i)
    assert read(v/"settings.json")==config
    assert (v/"restart.json").is_file()
    body=read(pt.fitted(h,a,i,k)/"approved.json")
    cfg=read(pt.fitted(h,a,i,k)/"settings.json")
    assert cfg["parent"]==config["model"] and pt.conf(cfg)==body["settings"]
    return dict(actor=a,seed=i,course=k,protocol=LOCK,model=body["flat"],old=cfg["parent"],
         size=cfg["inherited"],source=body["checkpoint"],alphabet=cfg["alphabet"],lesson=body["settings"],
         decision=digest(v/"fit.json"),prior=digest(v/"restart.json"),reader=config["links"],
         switch=config["sign"],
         controller=task.signature(config),cap=task.CAP,temp=library.TEMP,
         signal=task.signature([task.noise(i,d) for d in DRAWS]),release=revised.RELEASE,
         code={x:digest(Path(__file__).with_name(x+".py")) for x in FILES},torch=str(torch.__version__))


def actor(h,a,i,k,cfg):
    reader,port,info=pt.inherited(h,a,i,k)
    assert info["sha256"]==cfg["model"] and info["count"]==cfg["size"]
    assert info["checkpoint"]==cfg["source"] and info["alphabet"]==cfg["alphabet"]
    active=library.restore(h,a,i,"mixed")
    old=library.fit.restore(h,i,"ordered",library.fits(h,i))
    pins=library.Pins(reader.net.embedding.weight,port)
    author=page.Select(reader,port,pins,revised.Release(active),old)
    eye,source=library.load(h/"v2keywaylens","lines")
    tiles,stamp=library.atlas(h)
    weight=read(page.folder(h,a,i)/"fit.json")["weights"]["learned"]
    counts=dict(letters=source["weights"],atlas=stamp,field=library.count(active),
           signal=library.count(old),selector=len(weight))
    return author,weight,eye["light"],tiles,counts


def msg(writer,state,text):
    before=fingerprint(state)
    replies,s=ask(writer.reader,writer.port.mask,[text]*N,torch.zeros(task.CAP,N),task.CAP,state)
    assert fingerprint(state)==before
    return replies,s


def opening(w,i,d,mode):
    r=w.reader
    q=[task.request(j) for j in range(N)]
    if mode=="free":
        noise=torch.rand(task.CAP,N,dtype=torch.float64,generator=torch.Generator().manual_seed(task.noise(i,d)))
        return ask(r,w.port.mask,q,noise,task.CAP,None,False)
    assert mode=="given"
    word=task.COLOURS[d]
    sent=r.tokens(word)
    logits,state=r.advance([r.prompt([("user",text)]) for text in q])
    assert r.decode(sent)==word and bool(w.port.mask[sent].all())
    response=[dict(text=word,ids=sent,reason="end",blocked=0) for _ in range(N)]
    return response,r.advance([sent+[3]]*N,state)[1]


def readout(author,screen,weights,d,state,question):
    """A genuine page decision before any glyph currents. Alternatives are examiner-only."""
    start=fingerprint(state)
    x,stage=author.proposed(state,[question]*N)
    held=fingerprint(stage[1])
    calls=[]
    def page_at(j):
        calls.append(j)
        return screen.view(d,j)
    v,inlet=author.choose(stage,x,weights,page_at)
    see=v>0.
    assert calls==torch.nonzero(see).flatten().tolist()
    p=author.port.mask
    blank=torch.zeros(task.CAP,N)
    output,primary=decode_batch(author,inlet,p,blank,task.CAP,True)
    answers={"chosen":output}
    tails={"chosen":fingerprint(primary)}
    for label in task.SOURCES[1:]:
        idx={"own":d,"direct":-1,"empty":-1,"twin":1-d}[label]
        access=torch.full((N,),label!="direct",dtype=torch.bool)
        count=[]
        def fetch(j):
            count.append(j)
            return screen.view(idx,j)
        inlet=author.admit(stage,access,fetch)
        assert len(count)==int(access.sum())
        reply,s=decode_batch(author,inlet,p,blank,task.CAP,True)
        if label in ("direct","own"):
            yes=see if label=="own" else ~see
            page.compare(primary,s,yes)
            assert all(reply[j]==output[j] for j in range(N) if yes[j])
        answers[label]=reply
        tails[label]=fingerprint(s)
    assert start==fingerprint(state) and fingerprint(stage[1])==held
    assert answers["empty"]==answers["direct"]
    return dict(state=start,prepared=held,answers=answers,returned=tails,
           checks=see.int().tolist(),volts=v.tolist(),signals=x.tolist(),
           calls=calls,question=task.signature(question))


def keep(p,state,reload):
    if not reload and not p.is_file():
        atomic(p,lambda q:torch.save(state,q))
    old=torch.load(p,map_location="cpu",weights_only=True)
    assert fingerprint(old)==fingerprint(state)
    page.compare(state,old,torch.ones(N,dtype=torch.bool))
    return old if reload else state


def setting(p,config):
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").is_file():
        store(p/"settings.json",config)
    assert read(p/"settings.json")==config


def start(h,a,i,k):
    cfg=metadata(h,a,i,k)
    author,weights,light,tiles,totals=actor(h,a,i,k,cfg)
    p=folder(h,a,i,k)
    setting(p,dict(**cfg,**{"extra_"+name:v for name,v in totals.items()}))
    return p,author,weights,light,tiles


def name(d,sw,r):
    return str(d)+str(sw)+str(r)


def point(label,t,q):
    return label+str(t)+str(q)


def go(author,weights,light,tiles,p,i,mode,again):
    inputs={}
    ready={}
    hashes={}
    if again:
        meta=read(p/(mode+".json"))
        for f,h in meta["checkpoints"].items():
            assert digest(p/f)==h
    for d in DRAWS:
        intro,state=opening(author,i,d,mode)
        file=p/(mode+"start"+str(d)+".pt")
        state=keep(file,state,again)
        hashes[file.name]=digest(file)
        reply,ready[d]=msg(author,state,task.PAUSE)
        inputs[str(d)]=dict(opening=intro,initial=fingerprint(state),pause=reply,
                            interrupted=fingerprint(ready[d]))
    screen=page.Screen(light,tiles,inputs)
    world={}
    actions={}
    for d in DRAWS:
        for sw,r in task.HISTORIES:
            key=name(d,sw,r)
            if again and d!=sw:
                continue
            first,body=msg(author,ready[d],task.change(sw,r))
            if d==sw:
                file=p/(mode+key+".pt")
                body=keep(file,body,again)
                hashes[file.name]=digest(file)
            world[key]=dict(d=d,switch=sw,route=r,reply=first,proof=fingerprint(body))
            for t,queries in enumerate(task.QUERIES):
                for q,text in enumerate(queries):
                    if again and (d,r,t,q) not in SELECTION:
                        continue
                    out=readout(author,screen,weights,d,body,text)
                    actions[point(key,t,q)]=out
            print(mode,key,len(actions),flush=True)
    assert len(actions)==(len(SELECTION) if again else 48)
    return dict(inputs=inputs,worlds=world,actions=actions,
                screens=[screen.trace[t] for t in sorted(screen.trace)]),hashes


def subset(doc):
    pick=[name(d,d,r) for d,r,t,q in SELECTION]
    tags=[point(name(d,d,r),t,q) for d,r,t,q in SELECTION]
    assert len(set(pick))==4 and len(set(tags))==4
    return dict(inputs=doc["inputs"],screens=doc["screens"],
            worlds={key:doc["worlds"][key] for key in pick},
            actions={key:doc["actions"][key] for key in tags})


def verified(p,mode,get=read):
    row=get(p/(mode+".json"))
    assert row["settings"]==digest(p/"settings.json")
    assert row["text"]==digest(p/(mode+".private"))
    assert len(row["checkpoints"])==6
    for n,c in row["checkpoints"].items():
        assert digest(p/n)==c
    doc=read(p/(mode+".private"))
    table,gate=grade.summarize(doc,mode)
    assert row["scores"]==task.signature(table) and row["result"]==gate
    return doc,table,gate


def again_receipt(p,mode,doc):
    return dict(input=digest(p/(mode+".json")),branches=task.signature(subset(doc)),
        mode=mode,trials=N*len(SELECTION),choices=N*len(DRAWS))


@torch.inference_mode()
def run(h,a,i,k,phase):
    beginning=time.monotonic()
    p,author,weights,light,tiles=start(h,a,i,k)
    mode=phase.split("_")[0]
    again=phase.endswith("_restart")
    f=p/(mode+".json")
    if again or not f.is_file():
        doc,checkpoints=go(author,weights,light,tiles,p,i,mode,again)
        if again:
            assert read(f)["checkpoints"]==checkpoints
            original,_,_=verified(p,mode)
            assert doc==subset(original)
            replay=again_receipt(p,mode,original)
            fp=p/(phase+".json")
            if not fp.is_file():
                store(fp,replay)
            assert read(fp)==replay
        else:
            transcript=p/(mode+".private")
            private(transcript,doc)
            table,gate=grade.summarize(doc,mode)
            store(f,dict(text=digest(transcript),settings=digest(p/"settings.json"),
                 checkpoints=checkpoints,scores=task.signature(table),result=gate,
                 seconds=time.monotonic()-beginning))
    _,table,gate=verified(p,mode)
    print(a,i,k,phase,gate,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=task.PARENTS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("k",choices=task.COURSES)
    p.add_argument("phase",choices=PHASES)
    run(**vars(p.parse_args()))
