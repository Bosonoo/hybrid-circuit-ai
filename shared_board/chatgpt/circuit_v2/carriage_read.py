"""CARRIAGE examiner. Same reassembled writer, same two writing panels and older skills.
Use carriage_run.py. The prompt and its earlier replies are the only feedback.
"""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_run as sources
import carriage_cases as c
from carriage_cases import rb,t
import carriage_train as fit
import routebook_read as r
from routebook_read import key,prose,prev,s,w,torch,blue,guard,Clock,split
from test_routebook_public import total

PANELS=("novel","known")


def identify(src,out,i,a,d):
    net,part,fixed,pin=sources.writer(src,out,i,a)
    z=w.read(d/"fit.json")
    config=z["spec"]
    assert config["source"]==pin and config["fixed"]==fixed and config["code"]==fit.scripts()
    assert config["course"]["manifest"]==sources.COURSES[i-1]
    assert len(z["history"])==z["total"]==c.STEPS and z["resumed"]==10
    prior=w.read(d/"pre.json")
    assert config==prior["spec"]and z["history"][:110]==prior["history"]
    w.load_flat(d/"changed.f32",part,w.CHANGE,z["changed"])
    assert w.flat(net,part)==fixed and w.flat(net)==z["combined"]
    ref=dict(seed=i,split=a,parent=pin,whole=z["combined"],n=c.STEPS,active=w.CHANGE,
             fit=w.digest(d/"fit.json"),changed=z["changed"],fixed=fixed,spec=w.stamp(config))
    blue.fast.enable(False)
    return net.requires_grad_(False).eval(),ref


def make_views(home,i):
    ids=blue.b.encoder(home)
    tok,mask,letters,known,labels=r.prepare(home,i)
    familiar={}
    assert c.hashdata(c.balanced())==sources.PANEL and rb.audit()==c.TESTED==r.PIN
    for x,y in zip(rb.full(),c.balanced(),strict=True):
        idx=key(x)
        assert key(y)==idx
        assert [[v[k]for k in ("j","first","index","correct","opposite")]for v in x]==[
                [v[k]for k in ("j","first","index","correct","opposite")]for v in y]
        cropped=[{k:v[k] for k in ("request","story","cancel")}for v in y]
        visible=r.displayed(cropped,ids)
        assert visible==r.displayed(y,ids)
        familiar[idx]=dict(first=known[idx]["first"],**visible)
        assert all(v["request"]!=u["request"] and v["story"]!=u["story"]for v,u in zip(x,y,strict=True))
    for idx,v in familiar.items():
        other=familiar[idx[:2]+str(1-int(idx[2]))]
        reverse=familiar[idx[:1]+str(1-int(idx[1]))+idx[2:]]
        assert v["first"]==other["first"]and v["request"]==reverse["request"]
        for k in ("story","cancel"):assert v[k]==other[k]==reverse[k]
    return tok,mask,letters,dict(known=familiar,novel=known),labels


# ROUTEBOOK arithmetic copied to take an explicit set of case labels.
# Require agreement with the original grader on the original held stories.
def compare(lib,tok,legal,letters,groups,prior):
    def decode(tape,budget=12):return list(s.decode(tape,tok,legal,budget))
    result=[]
    for group in groups:
        idx=key(group)
        plain=lib["free"][idx]
        diag=lib["probe"][idx]
        starts=decode(plain["first"])
        assert plain["first"]["start"]==diag["start"]
        assert plain["first"]["end"]==plain["self"]["start"]
        other=idx[:2]+str(1-int(idx[2]))
        assert lib["free"][other]["first"]==plain["first"]
        views={}
        for lead in rb.LEADS:
            source=plain[lead]if lead=="self"else diag[lead]
            views[lead]=list(zip(decode(source["worker"]),decode(source["story"],rb.BUDGET),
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
            for lead in rb.LEADS:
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


def judge(group,lib,tok,mask,letters,panels):
    earlier=dict(panels=panels)
    groups=rb.full()if group=="novel"else c.balanced()
    data=compare(lib,tok,mask,letters,groups,earlier)
    if group=="novel":assert data==r.compare(lib,tok,mask,letters,earlier)
    for part in (0,2):
        for lead in rb.LEADS:
            total([row for row in data if row["part"]==part and row["lead"]==lead])
    return data


def scripts():
    return {**r.code(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("carriage_run","carriage_cases","carriage_read","test_routebook_public")}}


@torch.no_grad()
def run(src,out,i,a,phase):
    assert phase in ("exam","repeat")and a in c.ARMS
    again=phase=="repeat"
    start=time.monotonic()
    home=split(src,out)
    rooms=[]
    def check():
        rooms.append(guard(out))
        assert time.monotonic()-start<7200
    check()
    d=sources.location(out,i,a)
    p=d/(phase+".json")
    if p.is_file():
        proof=w.read(p)["proof"]
        assert proof["programs"]==scripts()and proof["ref"]["fit"]==w.digest(d/"fit.json")
        if again:assert proof==w.read(d/"exam.json")["proof"]
        return
    net,ref=identify(src,out,i,a,d)
    check()
    earlier=prev.exam(home,net,ref,d,phase,None)
    tok,mask,letters,panes,labels=make_views(home,i)
    ids=blue.b.encoder(home)
    trials={}
    clock=Clock(net,"cuda")
    assert clock.proof==earlier["clock"]["layout"]
    for j in r.ordered(list(range(4)),again):
        batch=t.pack(ids,2,j)
        trials[str(j)]=dict(question=t.c.seal(batch),reply=prev.tr.reply(clock,batch,mask))
    gold=[letters[v]for v in t.labels("decay")[2]]
    for z in trials.values():z["score"]=prev.tr.test(z["reply"],gold)
    print("CARRIAGE",i,a,phase,"reserved",[trials[str(j)]["score"]["complete"]for j in range(4)],flush=True)
    check()
    draws=r.rolls()
    # Finish all unaided writing before any intervention using examiner knowledge.
    tentative={k:r.free(clock,mask,panes[k],draws,again,check)for k in r.ordered(PANELS,again)}
    initial=w.stamp(tentative)
    libraries={}
    for k in r.ordered(PANELS,again):
        lib=dict(free=tentative[k],probe=r.diagnosis(clock,mask,panes[k],labels,draws,again,check))
        data=judge(k,lib,tok,mask,letters,trials)
        digest=r.r.store(d/(k+".json"),lib,again)
        libraries[k]=dict(results=data,library=digest,unassisted=w.stamp(lib["free"]),views=w.stamp(panes[k]))
        show=total([v for v in data if v["part"]==2 and v["lead"]=="self"])[0]
        print(i,a,phase,k,{f:show[f]for f in ("journeys","direct","form","bound","success","wait")},flush=True)
    assert w.stamp(tentative)==initial and torch.equal(draws,r.rolls())
    assert w.flat(net)==ref["whole"]
    assert all(tentative["known"][idx]["first"]==tentative["novel"][idx]["first"]
               for idx in tentative["known"])
    proof=dict(ref=ref,prior=earlier,panels=trials,groups=libraries,layout=clock.proof,steps=clock.ticks,
               free=initial,masks=w.stamp(mask.tolist()),rolls=r.freeze(draws),label=w.stamp(labels),
               questions=[c.TESTED,sources.PANEL],programs=scripts())
    if again:assert proof==w.read(d/"exam.json")["proof"]
    check()
    s.note(p,dict(proof=proof,seconds=time.monotonic()-start,high=max(rooms)))
    print("CARRIAGE verified",i,a,phase,w.stamp(proof),round(time.monotonic()-start,1),flush=True)
