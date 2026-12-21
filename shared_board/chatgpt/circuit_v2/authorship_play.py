"""AUTHORSHIP exact PORTAGE retest. One frozen writer per run on old questions and on new transfers."""
from pathlib import Path
import time
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorship_fit as training
import portage_cases as worlds
import authorship_cases as register
import autograph_play as original
import violin_run as exam
from violin_grade import group as summarize
from violin_cases import (WORLDS,LIMIT,QUERIES,signature,gold,grade,shortcuts)
from authorship_fit import (read,old,data,source,method,verify,wrap,setup,checksum,signature as conf,
                         folder as fitted,code,torch,STEPS,store,digest,COURSES,PARENTS)
from autograph_play import (paper,play,sample,private,fingerprint,DRAWS,RESTART,NOTES,PANELS,N,OLD,finalize)
PHASES=("events","check","openings","retention","restart")


def folder(h,a,i,k):
    return h/("v2authorshipread"+k+a+str(i))


def inherited(h,a,i,k):
    s,location=source(h,a,i)
    _,_,c=data(h,i,k)
    cfg=method(h,a,i,k,s,c)
    verified=[]
    for phase in ("pre","fit"):
        p=fitted(h,a,i,k,phase)
        sign=read(p/"approved.json")
        assert read(p/"settings.json")==cfg and conf(cfg)==sign["settings"]
        assert sign["steps"]==digest(p/"steps.jsonl")
        pre=phase=="pre"
        q=read(p/"proof.json")
        record=old.lines(p/"steps.jsonl")
        seal=verify(cfg,record,q,pre)
        assert conf(q)==sign["proof"] and sign["checkpoint"]==seal["sha256"]
        assert seal["flat"]==sign["flat"]
        verified.append(sign)
    assert verified[0]["proof"]==verified[1]["proof"]
    assert verified[0]["flat"]==record[0]["model"]
    setup("cpu",i)
    net=wrap(training.original(a,location,cfg,False),cfg,False)
    bank=training.retrieve(p,cfg,STEPS)
    net.load_delta(bank["model"])
    assert checksum(net.base)==bank["frozen"]==q["frozen"]
    assert checksum(net)==sign["flat"] and training.count(net)==cfg["trainable"]
    del bank
    net.eval().requires_grad_(False)
    path=h/"v2books/edition1/alphabet.json"
    assert digest(path)==cfg["alphabet"]
    reader=old.Reader(path,net,i)
    port=old.SheetAlphabet(path)
    port.audit(reader)
    return reader,port,dict(count=cfg["total"],origin=cfg["parent"],sha256=sign["flat"],
               checkpoint=sign["checkpoint"],alphabet=cfg["alphabet"],fit=conf(cfg),updates=STEPS)


def settings(h,a,i,k,weights):
    cfg=original.settings(h,a,i,k,weights)
    cfg.update(snapshot=register.lock(),old_events=worlds.lock(),clock=exam.SEAL,signature=conf(code()),library=original.conf(original.code()),
        audit={s:digest(Path(__file__).with_name(s+".py")) for s in
        ("authorship_play","portage_play","violin_run","violin_cases","violin_grade","autograph_play","autograph_cases")})
    return cfg


def familiar(reader,mask):
    """Held entities, exact practice grammar. An extra evaluation only."""
    replies=[]
    for group in range((WORLDS+N-1)//N):
        ids=exam.group(group)
        block=[worlds.control(j) for j in ids]
        _,s=reader.advance([[0,1,*reader.tokens(text)] for text,_ in block])
        before=fingerprint(s)
        for q in range(len(QUERIES)):
            question=" "+block[0][1][q]
            assert all(question==" "+requests[q] for _,requests in block)
            result,logits,after=exam.unassisted(reader,mask,s,question)
            assert fingerprint(s)==before
            top=exam.observed(reader,mask,ids,logits,result,q)
            for j,n in enumerate(ids):
                if group*N+j>=WORLDS:
                    continue
                line=block[j][0]
                assert reader.tokens(line)+reader.tokens(question)==reader.tokens(line+question)
                replies.append(dict(j=n,q=q,initial=before,tail=after,reply=result[j],**top[j]))
    return replies


def grade_familiar(replies):
    marks={}
    for row in replies:
        j,q=row["j"],row["q"]
        assert (j,q) not in marks
        answer=gold(j)[q]
        scores=grade(row["reply"],answer,q)
        cue,_=worlds.control(j)
        simple=shortcuts(cue,q)
        marks[j,q]=dict(j=j,question=QUERIES[q],**scores,
                  seen=int(row["p_gold"]>0),best=int(row["rank"]==1),
                  among_five=int(row["rank"]<=5),rank=row["rank"],p=row["p_gold"],memory=row["initial"],
                  top_symbol=int(row["winner"]==row["first_gold"]),prefix_gold=int(
                     row["reply"]["text"].startswith(answer)),blind=0,
                  **{k:int(v==answer) for k,v in simple.items()})
    assert len(marks)==WORLDS*len(QUERIES)
    items=[marks[k] for k in sorted(marks)]
    docs,gate=summarize(items,dict(telling="control",wording="control"))
    # This panel has no blind-history control. Never publish a dummy zero for it.
    for z in (*items,*docs["tasks"]):
        del z["blind"]
        del z["prefix_gold"]
    for z in docs["worlds"]:
        del z["blank_all"]
    return dict(items=items,**docs),gate


def events(p,reader,mask,again):
    cfg=read(p/"settings.json")
    p=p/"world"
    if not again:
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    f=p/"result.json"
    out=p/"answers.private"
    if not again and not f.exists():
        start=time.monotonic()
        tape,points=exam.make(reader,mask,p,False)
        rows,gate=exam.audit(tape,reader.tokens)
        private(out,tape)
        store(f,dict(config=digest(p/"settings.json"),text=digest(out),checkpoints=points,
                 grade=signature(rows),score=gate,panels=rows["panels"],seconds=time.monotonic()-start))
    doc=read(f)
    exam.verify(p,reader.tokens,doc)
    print(doc["panels"],doc["score"],flush=True)
    if not again:
        result=p/"control.json"
        privatefile=p/"control.private"
        if not result.is_file():
            start=time.monotonic()
            answers=familiar(reader,mask)
            rows,gate=grade_familiar(answers)
            private(privatefile,answers)
            store(result,dict(source=digest(f),text=digest(privatefile),score=gate,grade=signature(rows),
                              seconds=time.monotonic()-start))
        current=read(result)
        assert current["source"]==digest(f) and current["text"]==digest(privatefile)
        print("control",current["score"],flush=True)
    else:
        tape,checks=exam.make(reader,mask,p,True)
        assert checks==doc["checkpoints"]
        new=exam.check(p,tape)
        assert new==exam.check(p,read(out))
        again=p/"checked.json"
        if not again.exists():
            store(again,new)
        assert read(again)==new


@torch.inference_mode()
def run(h,a,i,k,mode):
    r,port,source=inherited(h,a,i,k)
    cfg=settings(h,a,i,k,source)
    p=folder(h,a,i,k)
    if mode in ("events","openings"):
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    if mode in ("events","check"):
        events(p,r,port.mask,mode=="check")
        return
    if mode=="restart":
        done=read(p/"result.json")
        assert done==finalize(p,cfg)
        checks={}
        for panel,d,example in RESTART:
            base,meta=paper(p,panel,cfg)
            t,m=play(r,port.mask,i,panel,(d,example))
            assert len(t)==len(m)==1
            q=str(d)
            assert t[q]=={k:base[q][k] for k in ("opening",*NOTES,example)}
            assert m[q]=={k:meta["trace"][q][k] for k in t[q]}
            checks[panel]=signature([t,m])
        status=dict(result=digest(p/"result.json"),restored=checks,
                    prompts=len(RESTART)*N,confirmed=len(RESTART)*N*(2+len(NOTES)))
        if not (p/"restart.json").exists():
            store(p/"restart.json",status)
        assert read(p/"restart.json")==status
        print(a,i,k,"replayed",status["confirmed"],flush=True)
        return
    for name in PANELS if mode=="openings" else OLD:
        result=sample(h,a,i,k,p,name,r,port.mask,cfg)
        print(a,i,k,name,*([result[u] for u in
            ("valid","immediate","later","item","edit","both_recall","both_whole","passed")]
            if name in PANELS else [result]),flush=True)
    if mode=="retention":
        done=finalize(p,cfg)
        if not (p/"result.json").exists():
            store(p/"result.json",done)
        assert done==read(p/"result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("mode",choices=PHASES)
    run(**vars(parser.parse_args()))
