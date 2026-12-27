"""ROUTEBOOK. One frozen writer through the journey, the worker question and two continuations.
python -I -B routebook_read.py INPUTS OUTPUTS exam 1/baseline 1/open 1/fresh
Use 'repeat' in a fresh process to replay in reverse order.
"""
from pathlib import Path
import sys,re,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import routebook_cases as c
import homeroom_read as h
import briar_read as r
from briar_read import w,torch,blue,s,prev,guard,Clock,Tokenizer,split
from seafold_read import freeze
from incharacter_grade import sentences,ngrams

PIN="a2a20c1ba90baabeff9c7c90f4f8506d5b02d64c28fadcd354a522665c8beae1"
ARMS=("baseline","open","fresh",*h.h.ALLOW)


def code():
    return dict(r.stamp(),**{v:w.digest(Path(__file__).with_name(v+".py"))
              for v in ("routebook_read","routebook_cases","crosstown_pack","homeroom_pack",
                        "homeroom_read","seafold_link")})


def source(home,trial,i,a):
    if a not in h.h.ALLOW:
        net,ref,_=prev.identity(home,trial,i,a)
        return net,ref
    d=h.location(trial,i,a)
    raw=bytearray()
    meta=h.h.verify(d,i,a,raw)
    ref=dict(seed=i,split=a,n=32000,parent=w.PARENTS[i-1],whole=meta["whole"],
             active=w.AMOUNT,fit=w.digest(d/"fit.json"),receipt=w.digest(d/"return.json"))
    net=prev.model.create(home/f"v2seafoldcourse{i}",i,"open")
    assert sys.byteorder=="little"and len(raw)==4*w.AMOUNT
    x=torch.frombuffer(raw,dtype=torch.float32)
    at=0
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(x[at:at+p.numel()].view(p.shape))
            at+=p.numel()
    assert at==w.AMOUNT and w.flat(net)==ref["whole"]
    blue.fast.enable(False)
    return net.requires_grad_(False).eval(),ref


def prior(trial,i,a,ref):
    if a=="baseline":
        assert ref["whole"]==w.PARENTS[i-1]
        return None
    root=(h.location(trial,i,a)if a in h.h.ALLOW else trial/f"v2crosstown_eval{i}"/a)
    proof=w.read(root/"exam.json")["proof"]
    assert ref==proof["ref"] and proof==w.read(root/"repeat.json")["proof"]
    return proof


def displayed(group,ids):
    return {kind:[[1,*ids(q[kind]),3,2]for q in group]for kind in ("request","story","cancel")}


def key(rows):
    return "".join(str(rows[0][k])for k in ("part","service","flip"))


def stimuli(ids):
    assert c.audit()==PIN
    template={p:c.t.pack(ids,p,0)for p in (0,2)}
    views,labels={},{}
    for group in c.full():
        idx=key(group)
        part=group[0]["part"]
        first=[list(template[part][q["index"]])for q in group]
        assert all([1,*ids(q["first"]),3,2]==[k for k in row if k]for row,q in zip(first,group,strict=True))
        tape=displayed(group,ids)
        blind=[{k:q[k]for k in ("request","story","cancel")}for q in group]
        assert tape==displayed(blind,ids)
        views[idx]=dict(first=first,**tape)
        labels[idx]={kind:[[ids(c.t.LETTERS[q[field]])[0],3]for q in group]
                     for kind,field in (("true","correct"),("opposite","opposite"))}
    for idx,v in views.items():
        other=views[idx[:2]+str(1-int(idx[2]))]
        reverse=views[idx[:1]+str(1-int(idx[1]))+idx[2:]]
        assert v["first"]==other["first"] and v["request"]==reverse["request"]
        for k in ("story","cancel"):assert v[k]==other[k]==reverse[k]
    return views,labels


def inspect(clock,mask,inputs):
    # Independent trace of the normal two-piece stop test. No station targets.
    p,st=clock.advance(inputs)
    un,u=prev.tr.choice(p)
    who,v=prev.tr.choice(p.masked_fill(~mask,-torch.inf))
    after,_=clock.advance([[k]for k in who.tolist()],st)
    last,x=prev.tr.choice(after.masked_fill(~mask,-torch.inf))
    assert torch.isfinite(p).all()and torch.isfinite(after).all()
    return torch.stack([un,u,who,v,last,x],1).tolist(),st


def paths(clock,mask,seen,state,draws,reverse):
    saved=freeze(state)
    worker,point=s.answer(clock,mask,seen["request"],state.clone())
    result=dict(start=saved,worker=worker)
    for k in (("cancel","story")if reverse else ("story","cancel")):
        result[k]=s.answer(clock,mask,seen[k],point.clone(),draws if k=="story"else None)[0]
    assert saved==freeze(state)and worker["end"]==freeze(point)
    return result


def ordered(rows,rev):
    return reversed(rows)if rev else rows


def free(clock,mask,views,draws,reverse,check):
    library={}
    for idx in ordered(list(views),reverse):
        check()
        v=views[idx]
        first,st=s.answer(clock,mask,v["first"],None)
        answer=paths(clock,mask,v,st,draws,reverse)
        assert freeze(st)==first["end"]==answer["start"]
        library[idx]={"first":first,"self":answer}
    return library


def diagnosis(clock,mask,views,labels,draws,reverse,check):
    # Called only after all free histories. Each fork starts anew.
    library={}
    for idx in ordered(list(views),reverse):
        check()
        v=views[idx]
        reply,st=inspect(clock,mask,v["first"])
        item=dict(inspect=reply,start=freeze(st))
        for lead in ordered(("true","opposite"),reverse):
            _,modified=clock.advance(labels[idx][lead],st.clone())
            assert freeze(st)==item["start"]
            item[lead]=paths(clock,mask,v,modified,draws,reverse)
        library[idx]=item
    return library


def event(q,lines,reverse=False):
    q=dict(q,bad="")
    if reverse:q["worker"],q["other"]=q["other"],q["worker"]
    return s.ground(q,lines)


def prose(q,tale):
    text=tale["text"]
    words=s.score.c.words(text)
    lines=sentences(text)
    six=ngrams(text,6)
    triples=list(zip(lines,lines[1:],lines[2:]))
    ended=int(tale["reason"]=="end")
    punct=int(bool(re.search("[.!?][\x22'\\]\\)]*$",text.rstrip())))
    repeated=len(triples)-len(set(triples))
    form=int(ended and punct and len(words)>=30 and len(set(lines))>=4 and
             not repeated and len(set(six))*10>=len(six)*7)
    right=event(q,lines)
    wrong=event(q,lines,True)
    return dict(words=len(words),different=len(set(lines)),ended=ended,form=form,
                worker_word=int(q["worker"].lower()in words),other_word=int(q["other"].lower()in words),
                tool_word=int(q["tool"]in words),effect_word=int(q["effect"]in words),
                event=right,contrary=wrong,exclusive=right*(1-wrong),
                composed=right*(1-wrong)*form,story_hash=w.stamp(tale))

def compare(lib,tok,legal,letters,prior=None):
    def decode(tape,budget=12):return list(s.decode(tape,tok,legal,budget))
    result=[]
    for group in c.full():
        idx=key(group)
        plain=lib["free"][idx]
        diag=lib["probe"][idx]
        starts=decode(plain["first"])
        assert plain["first"]["start"]==diag["start"]
        assert plain["first"]["end"]==plain["self"]["start"]
        other=idx[:2]+str(1-int(idx[2]))
        assert lib["free"][other]["first"]==plain["first"]
        views={}
        for lead in c.LEADS:
            source=plain[lead]if lead=="self"else diag[lead]
            views[lead]=list(zip(decode(source["worker"]),decode(source["story"],c.BUDGET),
                                 decode(source["cancel"]),strict=True))
        for q,first,rr in zip(group,starts,diag["inspect"],strict=True):
            j=q["j"]
            if prior is not None and q["part"]==2:
                assert prior["panels"]["0"]["reply"][q["index"]]==rr
            a=first["ids"]
            short=int(first["reason"]=="end" and len(a)==1)
            assert (a[0] if a else 3)==rr[2]
            if a:assert (a[1]if len(a)>1 else 3)==rr[4]
            for lead,tgt in (("true","correct"),("opposite","opposite")):
                if short and a[0]==letters[q[tgt]]:
                    assert views["self"][j]==views[lead][j]
            station=prev.tr.test([rr],[letters[q["correct"]]])["complete"]
            assert not station or (short and a[0]==letters[q["correct"]])
            for lead in c.LEADS:
                worker,story,cancel=views[lead][j]
                data=prose(q,story)
                chosen=s.exact(worker,q["worker"])
                rival=s.exact(worker,q["other"])
                wait=int(not cancel["ids"] and cancel["reason"]=="end")
                grounded=chosen*data["composed"]*wait
                result.append(dict(part=q["part"],j=j,service=q["service"],flip=q["flip"],
                    index=q["index"],lead=lead,station=station,tie=int(rr[3]or rr[5]),
                    station_blocked=first["blocked"],response=w.stamp(first),
                    direct=chosen,alternative=rival,wait=wait,bound=grounded,
                    following=rival if lead=="opposite"else chosen,
                    success=grounded*station if lead=="self"else 0,
                    blocked=worker["blocked"]+story["blocked"]+cancel["blocked"],
                    name_hash=w.stamp(worker),replies=w.stamp([worker,story,cancel]),**data))
    assert len(result)==288
    return result


def rolls():
    return torch.from_numpy(np.random.default_rng(c.SALT).random((c.BUDGET,12)))


def prepare(home,i):
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    ids=blue.b.encoder(home)
    letters=c.t.stations(ids)
    assert mask[letters].all() and mask[3]
    seen,labels=stimuli(ids)
    return tok,mask,letters,seen,labels


@torch.no_grad()
def run(home,trial,i,a,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3) and a in ARMS and phase in ("exam","repeat")
    start=time.monotonic()
    rooms=[]
    def check():
        rooms.append(guard(trial))
        assert time.monotonic()-start<3600
    check()
    d=trial/f"v2routebook{i}"/a
    d.mkdir(parents=True,exist_ok=True)
    p=d/(phase+".json")
    again=phase=="repeat"
    if p.exists():
        proof=w.read(p)["proof"]
        assert proof["scripts"]==code() and proof["fixed"]==PIN and proof["ref"]["split"]==a
        if again:assert proof==w.read(d/"exam.json")["proof"]
        return
    net,ref=source(home,trial,i,a)
    earlier=prior(trial,i,a,ref)
    tok,mask,letters,seen,labels=prepare(home,i)
    draws=rolls()
    clock=Clock(net,"cuda")
    original=free(clock,mask,seen,draws,again,check)
    raw=w.stamp(original)
    diag=diagnosis(clock,mask,seen,labels,draws,again,check)
    assert raw==w.stamp(original) and torch.equal(draws,rolls())
    lib=dict(free=original,probe=diag)
    assert w.flat(net)==ref["whole"]
    if earlier is not None:assert earlier["clock"]["layout"]==clock.proof
    results=compare(lib,tok,mask,letters,earlier)
    data=r.store(d/"library.json",lib,again)
    proof=dict(ref=ref,scripts=code(),fixed=PIN,rolls=freeze(draws),observed=w.stamp(seen),
               gold=w.stamp(labels),mask=w.stamp(mask.tolist()),layout=clock.proof,steps=clock.ticks,
               earlier=w.stamp(earlier)if earlier else "",free=raw,library=data,results=results)
    if again:assert proof==w.read(d/"exam.json")["proof"]
    check()
    s.note(p,dict(proof=proof,seconds=time.monotonic()-start,high=max(rooms)))
    print("ROUTEBOOK",i,a,phase,clock.ticks,round(time.monotonic()-start,2),w.stamp(proof),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    trial=Path(sys.argv[2])
    home=split(Path(sys.argv[1]),trial)
    for item in sys.argv[4:]:
        seed,arm=item.split("/")
        run(home,trial,int(seed),arm,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
