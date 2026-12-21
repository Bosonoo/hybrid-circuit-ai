"""LEAFMARK free writer. Never send an oracle prefix or name to the speaker."""
from pathlib import Path
import sys
import time
import re
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reopen_run as r
from reopen_finish import checked
from reopen_cases import TWIN,term
from tailpiece_run import consume,sealed,sample
from leafmark_cell import WriterState,encode
from leafmark_fit import prepare,trained,main,sig,digest,save
from leafmark_cases import HELD,TESTS


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("leafmark_run","leafmark_cases","leafmark_fit","leafmark_cell",
             "reopen_cases","reopen_run","reopen_finish","daybook_cell","galley_run")}


def draft(pair,eye,arms,ask,i,real):
    net=pair[0].net
    light=eye.line(encode(ask),False)
    states={v:m.sense(None,light) for v,m in arms.items()}
    assert not any(z.page for z in states.values())
    seed=r.initialize(i)
    if real:
        # Exactly zero aperture until a document is sensed. During the
        # writer's own actions the new structure holds its previous value.
        (h,g),text,info,_=r.respond(pair,(None,seed),ask,r.LIMIT)
    else:
        # The controlled transfer panels have an external paper, not a
        # further self-generated manuscript or a supplied answer prefix.
        _,h=net(torch.tensor([[0,*consume(*pair,ask)]]))
        g=seed
        text,info="",{}
    return {v:WriterState(h,z,g) for v,z in states.items()},text,info


def view(pair,eye,arms,start,w,atlas,d,paper):
    if paper is None:
        return start,dict(legible=1,size=0,expected=0,frame="",light="",steps=0)
    raw,meta=r.read_view(w,atlas,d,paper)
    if raw is None:
        return {},dict(meta,steps=0)
    u=next(iter(start.values()))
    (h,g),count=r.expose(pair,(u.parent,u.rng),raw)
    pulse=eye.line(raw,True)
    return {v:WriterState(h,m.sense(start[v].field,pulse,True),g) for v,m in arms.items()},dict(meta,steps=count)


def reply(pair,eye,region,old,message,limit):
    # Read only the incoming owner's prompt and continue after the existing
    # end-of-line pulse. Neither the question class nor a gold length is input.
    reader,port=pair
    net=reader.net
    live,prior,rng=old
    for c in [*consume(reader,port,message),2]:
        y,live=net(torch.tensor([[c]]),live)
    z=region.sense(prior,eye.line(encode(message),False))
    current=region.return_current(z)
    before=sealed(live).clone()
    assert not live[-1][1].any()
    emitted=[]
    blocked=0
    for j in range(limit):
        raw=region.combine(y[0,-1],current,j)
        k,rng=sample(raw,rng,port.mask)
        if j==0:
            first=k
        blocked+=int(not bool(port.mask[raw.argmax()]))
        y,live=net(torch.tensor([[k]]),live)
        if k==3:
            break
        emitted.append(k)
    assert torch.equal(sealed(live),before)
    text=reader.decode(emitted)
    assert text.isascii() and all(c=="\n" or 32<=ord(c)<127 for c in text)
    record=dict(draws=j+1,blocked=blocked,first=first,gate=float(current[1][0]),
                spell=float(current[1].sum()),finish=float(z.stop.sigmoid()),
                level=float(z.use.sigmoid()),ended=int(k==3))
    return WriterState(live,z,rng),text,record


def grade(a,b,mode,kind,text,ended,original):
    if mode=="altered" and kind!="owner":
        a,b=b,a
    answer=text.strip()
    words=len(re.findall(r"[A-Za-z]+",answer))
    own=bool(term(a).search(answer))
    other=bool(term(b).search(answer))
    form=answer.endswith((".","?","!")) and len(re.findall(r"[.!?]",answer))==1
    echo=bool(answer and answer.casefold() in original.casefold())
    good=(own and not other and words>=4 and form and "\n" not in text and not echo
          if kind=="line" else answer==a)
    return dict(answer=r.digest_text(text),words=words,form=int(form),mentions=int(own),
                rival=int(other),duplicate=int(echo),line_break=int("\n" in text),
                success=int(bool(ended and good)),unknown=int(ended and answer=="unknown"),
                starts=int(bool(term(a).match(answer))))


def identity(text,old,first):
    return dict(answer=r.digest_text(text),draws=old["draws"],first=first,ended=old["submitted"],
                blocked=old["blocked"])


def verify(a,b):
    assert all(a[k]==b[k] for k in ("answer","draws","first","ended","blocked"))


def one(path,cfg,origin,eye,arms,d,real):
    _,prior,old,meta,pair,w,atlas=origin
    stamp=sig(cfg)
    j=d["i"]
    if r.inspect(path,stamp):
        return digest(path)
    t=time.monotonic()
    if real:
        previous=r.load(prior/("case%d.json"%j))
        details,record=checked(old,j)
        assert previous["prior"]==details
        request=r.ask(d,"draft")["prompt"]
        pages,additional=r.papers(d,record)
        assert all(previous[k]==v for k,v in additional.items())
        a,b=d["name"],TWIN[j]
        required=details["typed"]
        questions=r.QUESTIONS
    else:
        record=d["own"]
        request=d["prompt"]
        pages=dict(own=record,altered=d["altered"],blank="")
        a,b=d["a"],d["r"]
        details=dict(typed=0,source=sig(d))
        additional=dict(eligible=1)
        required=True
        questions=HELD
    answer={v:{} for v in arms}
    conditions={}
    body={}
    clean={}
    if required:
        start,text,label=draft(pair,eye,arms,request,meta["seed"],real)
        if real:
            assert text==record and label["text"]==details["paper"]
            assert label["submitted"] and label["draws"]==details["draws"]
        for mode in (r.VIEWS if real else ("own","altered","blank")):
            source,conditions[mode]=view(pair,eye,arms,start,w,atlas,d,pages.get(mode))
            if real:
                assert conditions[mode]==previous["views"][mode]
            if not source:
                continue
            first=next(iter(source.values()))
            copy=r.replay((first.parent,first.rng))
            for role,msg,limit in questions:
                key=mode+"_"+role
                if role=="usual":
                    _,direct,mark,lead=r.respond(pair,r.replay(copy),msg,limit)
                    clean[key]=identity(direct,mark,lead)
                    body["plain_"+key]=direct
                for v,m in arms.items():
                    initial=source[v]
                    earlier=initial.field.bank.clone()
                    _,free,stats=reply(pair,eye,m,initial,msg,limit)
                    assert torch.equal(earlier,initial.field.bank)
                    assert r.state_distance(copy[0],first.parent)==0 and torch.equal(copy[1],first.rng)
                    grades=grade(a,b,mode,role,free,stats["ended"],record)
                    if real:
                        check=r.assess(d,mode,role,free,stats["ended"],record)
                        assert all({**grades,**stats}[k]==x for k,x in check.items())
                    report=dict(**grades,**stats)
                    if mode=="absent":
                        verify(report,previous["replies"][key])
                        assert not stats["spell"]
                    if role=="usual":
                        ordinary=clean[key]
                        report["unchanged"]=int(all(report[k]==ordinary[k] for k in ordinary))
                        report["success"]=report["unchanged"]
                    body[v+"_"+key]=free
                    answer[v][key]=report
    row=dict(settings=stamp,number=j,original=int(real),prior=details,
             views=conditions,replies=answer,direct=clean,**additional,seconds=time.monotonic()-t)
    r.pack_private(path,row,body)
    print(path.stem,details["typed"],additional["eligible"],
            [sum(x["success"] for x in a0.values()) for a0 in answer.values()],round(row["seconds"],1),flush=True)
    return digest(path)


@torch.no_grad()
def run(h,f,i,c):
    out,origin,exam,_,sensor,old=prepare(h,f,i,c)
    models=trained(out,old)
    base=out/"test"
    base.mkdir(exist_ok=True)
    cfg=dict(original=digest(out/"settings.json"),fits=digest(out/"result.json"),
             transfer=sig(exam),programs=sources(),expected=TESTS)
    save(base/"settings.json",cfg)
    receipts={}
    for mode,items in (("paper",origin[0]),("check",exam)):
        for d in items:
            key=mode+str(d["i"])
            receipts[key]=one(base/(key+".json"),cfg,origin,sensor,models,d,mode=="paper")
    save(base/"result.json",dict(settings=sig(cfg),cases=receipts))


if __name__=="__main__":
    main(run)
