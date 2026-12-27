"""QUILTR. Locate the first late loss with the evaluated weights, no updates."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quiltr_measure import Desk,base,f,cell,w,torch,files,read,pin,sha,fingerprint,guard,output
from quiltr_counts import rows,buckets


def fresh(actor,old,d):
    trials=w.r.fresh(d)
    prior=actor.blank(len(trials))
    for messages in zip(*(card[0]for card in trials),strict=True):
        prior,_=actor.receive(prior,messages)
    rows=[]
    proof=fingerprint(prior)
    hh=[]
    for j,(_,prompts,path,cancel,missing,_)in enumerate(trials):
        noun,=[t for t in w.a.WORD.findall(missing)if t in w.r.MISSING]
        other=missing.replace(noun,path[0])
        assert other in prompts[2:]
        side=prompts.index(other)
        hh.append((missing,other,noun,path[0],side,path[-1]if side==3 else path[1]))
    for seen in (0,1):
        text=[t[seen]for t in hh]
        _,before=actor.receive(prior,text)
        raw=actor.s.lines(text)
        addr=actor.floor.activity(raw)[0]
        _,_,(_,_,query),_,_,_,info=cell.contact(actor.floor,actor.reader,prior[0],raw,prior[1],check=True)
        position=[w.a.position(t[seen],t[2+seen])for t in hh]
        oracle=addr[torch.arange(len(hh)),position]
        trace=cell.route.chain(prior[0],oracle)
        actual=cell.route.chain(prior[0],query)
        hypothetical=actor.reader.quality(cell.route.features(trace))
        def strength(x):return torch.linalg.vector_norm(x[:,0,:cell.ADDR],dim=-1)/8
        first=strength(trace)
        chosen=strength(actual)
        for j,(u,card)in enumerate(zip(before,hh,strict=True)):
            op=3 if card[4]==2 else 5
            assert info["intent"][j].item()==u["intent"]
            if not seen:assert old[2*j]["absent"]==u["silent"]and old[2*j]["hold"]==u["stayed"]
            else:assert old[2*j+1]["near"if op==3 else"far"]==actor.check(u,op,card[-1])
            yes=int(u["intent"]in (3,4,5))
            strong=int(info["quality"][j,0]>0.)
            exact=int(u["site"]==position[j]+1)
            reason=("quiet"if u["silent"]else "wrongtask"if not yes else "wrongsite"if not exact else
                    "missed"if not strong else "accepted")
            rows.append(dict(depth=d,j=j,seen=seen,form=card[4]-2,key=pin(card[seen]),site=exact,
                  certain=u["point"],relationship=yes,intent=u["intent"],action=u["action"],correct=op,
                  accepted=strong,active=1-u["silent"],written=1-u["stayed"],issue=reason,
                  echo=round(chosen[j].item()*1000000),direct=round(first[j].item()*1000000),
                  named=int(hypothetical[j,0]>0.),trace=pin(u)))
    assert proof==fingerprint(prior)
    return rows


def interruptions(actor,old):
    stories=w.switch()
    prior=actor.blank(len(stories))
    logs=[]
    for lines in zip(*(x[2]for x in stories),strict=True):
        prior,data=actor.receive(prior,lines)
        logs.append(data)
    records=[]
    cols=("write","select","switch","chat","cancel","follow")
    for j,(_,side,lines,facts,goal)in enumerate(stories):
        actions=[data[j]for data in logs]
        row=old[j]
        assert row["j"]==j and pin(actions)==row["trace"]
        issue=next((h for h,k in enumerate(cols)if not row[k]),6)
        for idx,t in enumerate(actions):
            spelling=-1
            if goal[idx]in (2,3,4):
                m=goal[idx]-2
                target=facts[side if idx==1 else 1-side][m]
                spelling=actor.exact(t,m,target)
            records.append(dict(j=j,k=idx,task=cols[idx],first=int(idx==issue),ok=row[cols[idx]],
                 changed=1-t["stayed"],location=t["site"],refer=int(t["site"]==0),
                 target=goal[idx],intent=t["intent"],action=t["action"],spell=spelling,
                 confident=t["pulse"],request=pin(lines[idx]),record=pin(t)))
    return records


def notes(actor,old):
    deck=w.b.deck()
    prior=actor.blank(len(deck))
    for lines in zip(*(x[0]for x in deck),strict=True):
        prior,_=actor.receive(prior,lines)
    records=[]
    for q in (0,1):
        _,answer=actor.receive(prior,[x[1][q]for x in deck])
        for j,(k,line)in enumerate(zip(deck,answer,strict=True)):
            match=int(all(actor.three(line,k[2][0])))
            right=match*actor.check(line,6)
            assert right==old[j]["requested"if q==0 else"note"]
            records.append(dict(j=j,branch=q,request=pin(k[1][q]),right=right,name=match,refer=int(line["site"]==0),
                      action=line["action"],purpose=int(line["action"]==6),record=pin(line)))
    return records


def summary(items,turns,subjects):
    first=buckets(items,"seed","seen")
    stop=buckets(turns,"seed")
    earlier=buckets(subjects,"seed","branch")
    stats=[]
    for i in (1,2,3):
        no=first[i,0]
        yes=first[i,1]
        assert len(no)==len(yes)==192 and len(stop[i,])==48*6
        assert [(r["depth"],r["j"])for r in no]==[(r["depth"],r["j"])for r in yes]
        why=("wrongtask","wrongsite","accepted","missed")
        changes={k:sum(r["first"]for r in stop[i,]if r["task"]==k)for k in
                   ("write","select","switch","chat","cancel","follow")}
        assert sum(changes.values())<=48
        assert sum(r["active"]for r in no)==sum(r["issue"]in why for r in no)
        for b in range(2):
            assert len(earlier[i,b])==48
        stats.append(dict(seed=i,positive=sum(r["active"]for r in yes),negative=sum(r["active"]for r in no),
                 quiet_paired=sum(x["active"]and not y["active"]for x,y in zip(yes,no,strict=True)),
                 named_yes=sum(r["named"]for r in yes),named_no=sum(r["named"]for r in no),
                 switched=sum(r["written"]for r in no),notes_ok=sum(r["right"]for r in earlier[i,1]),
                 notes_fact=sum(r["name"]for r in earlier[i,1]),notes_kind=sum(r["purpose"]for r in earlier[i,1]),
                 **{k:sum(r["issue"]==k for r in no)for k in why},**changes))
    return stats


@torch.no_grad()
def run(home):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    items=[]
    changes=[]
    subjects=[]
    for i in (1,2,3):
        started=time.monotonic()
        reader,end=f.load(home,i,"rc")
        d=f.path(home,i,"rc")
        ref,=[r for r in rows("fits","quiltr")if r["seed"]==i and r["arm"]=="rc"]
        p=read(d/"repeat.json")["proof"]
        assert pin(p)==ref["result"]and sha(d/"repeat.json")==ref["repeat"]and files()==p["version"]
        prior,s=base.load_base(home,i)
        floor=base.load(home,i,"keep",prior)[0]
        assert fingerprint(floor.state_dict())==end["cfg"]["floor"]
        actor=Desk(s,floor,reader,"learn")
        raw=p["data"]["learn"]
        def add(target,data):
            target.extend(dict(seed=i,**row)for row in data)
        for d,n in ((4,"four"),(6,"six")):add(items,fresh(actor,raw[n],d))
        add(changes,interruptions(actor,raw["switches"]))
        add(subjects,notes(actor,raw["subjects"]))
        assert fingerprint(reader.state_dict())==ref["model"]
        guard(home,started)
    scores=summary(items,changes,subjects)
    sets=("availability","lost","topics","errors")
    for name,batch in zip(sets,(items,changes,subjects,scores),strict=True):
        for k in range(0,len(batch),480):output(f"quiltr_{name}_{k//480+1:03d}.csv",batch[k:k+480])
    verify()


def verify():
    expected=summary(*[list(rows(x,"quiltr"))for x in ("availability","lost","topics")])
    assert list(rows("errors","quiltr"))==expected
    for t in expected:print(t)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:run(Path(sys.argv[1]))
    else:verify()
