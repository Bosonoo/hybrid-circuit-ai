"""LASTLETTER. Only a proposed internal voltage and read probabilities reach the gate."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parenthesis_cell import task as old, State, body, state, parent, language, observe, lesson
import pagecall_cell as control
from turnphrase_cases import base as transfer

PANELS=("warm","same","new","shared","aside","extra","unseen")
TRANSFER=("new","aside","extra","unseen")
PROBES=("clean","first_missing","third_missing","tail_missing","quarter","strong","empty")
LATE=("third_missing","tail_missing","quarter","strong")
SALT=42641749
RULES=("first","second","weakest","placed","padding","mean","never","always","weak")
PREFIX=("Vul","Kli","Wyl","Ohu","Fre","Thy","Lyn","Zom")
ENDING=("erio","ule","ir","tony","am","itha","ille","ena","olin","aba","as","ina")
SLOT=("original","active","offer","display","defer")


def deck(panel):
    if panel in old.PANELS:
        return old.new_cases(panel)
    if panel in ("extra","unseen"):
        return transfer(panel)
    if panel=="aside":
        return old.new_cases("same")
    assert panel=="shared"
    g=np.random.default_rng(SALT)
    rows=[]
    pick=lambda seq:seq[int(g.integers(len(seq)))]
    for _ in range(128):
        front=pick(PREFIX)
        x,y,z=[front+ENDING[j] for j in g.choice(len(ENDING),3,replace=False)]
        own=pick(old.INTRO).format(x)
        q=tuple(pick(t) for t in old.course.orig.TRAIN)
        page=pick(old.PAPER)
        for k,line in enumerate(pick(old.course.orig.STUDY)):
            rows.append(old.Trial((own,line.format(y)),q,page.format(x),page.format(z),
                                (x,y if k else x,y,x,""),z))
    return rows


def lock():
    tokens={t+e for t in PREFIX for e in ENDING}
    assert len(tokens)==96 and max(map(len,tokens))<body.CODE
    assert not tokens.intersection(old.course.NAMES+old.course.orig.NAMES+old.course.orig.FRESH+old.NAMES)
    f=hashlib.sha256(repr((old.check(),PANELS,SALT,PROBES,RULES,TRANSFER)).encode())
    for panel in PANELS:
        rows=deck(panel)
        assert len(rows)==256 and all(len(r.history)==2 for r in rows)
        for j,r in enumerate(rows):
            assert r.target[0]==r.target[3] and r.target[1]==r.target[2 if j%2 else 0]
            if panel=="shared":
                assert len({w[:3] for w in (r.target[0],r.target[2],r.alternative)})==1
                assert len({r.target[0],r.target[2],r.alternative})==3
        f.update(repr(rows).encode())
    return f.hexdigest()


def intervene(s,rows,which):
    assert which in PROBES
    letters=s.values.clone()
    if which=="first_missing":
        letters[:,:,:6]=0.
    elif which=="third_missing":
        letters[:,:,12:18]=0.
    elif which=="tail_missing":
        letters[:,:,12:]=0.
    elif which=="quarter":
        letters[:,:,12:]*=.25
    elif which=="strong":
        delta=torch.from_numpy(np.stack([body.voltage(r.target[0])*body.voltage(r.alternative)
                                            for r in rows]))
        letters[:,:,12:]*=delta[:,None,12:]
        assert torch.equal(letters.abs(),s.values.abs())
    elif which=="empty":
        letters.zero_()
    if which in LATE:
        assert torch.equal(letters[:,:,:12],s.values[:,:,:12])
    return State(s.volts,letters)


def signs(v,uniform):
    # Sub-threshold or out-of-alphabet contacts, as well as a zero symbol,
    # terminate the tentative word. Count the failing letter or stop itself.
    b=len(v)
    z=v.reshape(b,body.CODE,6)
    raw=((z>0).long()*(1<<torch.arange(6))).sum(2)
    end=(raw==0)|(raw>52)|(z.abs().amin(2)<1e-6)
    pos=torch.arange(body.CODE)
    last=torch.where(end,pos,body.CODE-1).amin(1)
    mask=pos[None,:]<=last[:,None]
    energy=z.abs().mean(2)
    low=energy.masked_fill(~mask,torch.inf).argmin(1)
    other=energy.argmin(1)
    j=torch.arange(b)
    where=(uniform*(last+1)).long()
    assert ((where>=0)&(where<=last)&(low<=last)).all()
    probes=dict(first=z[:,0],second=z[:,1],weakest=z[j,low],
             placed=z[j,where],padding=z[j,other],mean=z.abs().mean(1))
    return probes,last,low


def votes(p,v,w,uniform):
    pool,end,minima=signs(v,uniform)
    by={key:control.request(p,col,w,"joint") for key,col in pool.items()}
    assert torch.equal(by["first"],control.request(p,v,w,"joint"))
    by.update(never=control.request(p,v,w,"original"),always=control.request(p,v,w,"always"),
              weak=control.request(p,v,w,"weak"))
    assert tuple(by)==RULES
    return by,end,minima


def measure(vote,route,direct,visible,opposite):
    def shaped(x):
        return x.reshape(-1,5)
    use=vote.numpy()
    r=route.numpy()
    assert np.all(~use|(r==2))
    hit=shaped(np.where(use,visible,direct))
    active=shaped(use)
    stale=active[1::2,1]
    correct=hit.all(1)
    mask=shaped(np.where(use|(r==1),opposite,direct))
    yes=shaped(visible&~direct&use)
    no=shaped(~visible&direct&use)
    r0=shaped(direct)
    assert np.array_equal(hit,r0.astype(int)+yes-no)
    tag=dict(pairs=int((correct[0::2]&correct[1::2]).sum()),full=int(correct.sum()),
             hits=int(hit.sum()),calls=int(use.sum()),explicit=int((r==1).sum()),
             stale=int(stale.sum()),origin_go=int(active[:,0].sum()),
             acquired=int(yes.sum()),spoiled=int(no.sum()),swapped=int(mask[:,0].sum()),
             own_gain=int(yes[:,0].sum()),own_spoil=int(no[:,0].sum()),
             value10=int(hit.sum()*10-use.sum()),
             **{k:int(hit[:,j].sum()) for j,k in enumerate(SLOT)})
    return dict(hit=hit,calls=active,other=mask),tag


def panel(out,net,head,weights,panel,reverse):
    rows=deck(panel)
    s=state(net,rows)
    if panel=="aside":
        for n in range(1,5):
            lines=[old.interlude(j,n,"person") for j in range(len(rows))]
            s=net.tick(*observe(lines),body.OWNER,s)[0]
    key=parent.identity(s)
    x,y=language(net,rows,s)
    uniform=torch.rand(len(y),generator=torch.Generator().manual_seed(SALT+PANELS.index(panel)))
    prior=votes(x,y,weights,uniform)[0]
    probes=PROBES if panel not in ("extra","unseen","aside") else ("clean",)
    for event in probes[::-1] if reverse else probes:
        active=intervene(s,rows,event)
        p,v=language(net,rows,active)
        assert torch.equal(x,p)
        choices,end,index=votes(p,v,weights,uniform)
        if event in LATE:
            assert torch.equal(v[:,:12],y[:,:12]) and torch.equal(prior["first"],choices["first"])
        # Display and targets first enter after the votes. They cannot change a decision.
        route,direct,page,free,gold,sheet=lesson.valid_options(net,head,rows,p,v)
        alt=lesson.eyes(net,head,rows,"twin")
        rival=gold.astype(object)
        rival[3::5]=np.asarray([r.alternative for r in rows])
        masks={}
        for rule in RULES:
            t,stat=measure(choices[rule],route,direct,page,alt==rival)
            masks[rule]=t
            before=masks["first"]
            net_gain=t["hit"]&~before["hit"]
            lost=~t["hit"]&before["hit"]
            stale=t["calls"][1::2,1]&~before["calls"][1::2,1]
            out["totals"].append(dict(panel=panel,probe=event,rule=rule,**stat,
              late_repairs=int(net_gain[:,0].sum()),original_losses=int(lost[:,0].sum()),
              update_losses=int(lost[1::2,1].sum()),extra_stale=int(stale.sum()),
              distinct=int((t["calls"]!=before["calls"]).sum())))
        out["checks"].append(dict(panel=panel,probe=event,root=key,held=parent.identity(active),
            old_flips=int((prior["first"]!=choices["first"]).sum()),weak_index=int((index[::5]>0).sum()),
            rival=int((free[::5]==np.array([r.alternative for r in rows])).sum()),
            old_correct=int(direct[::5].sum()),readable=int(page[::5].sum()),
            self_route=int(route[::5].eq(2).sum())))
        for j in range(len(rows)):
            def code(b):
                return sum(int(q)<<k for k,q in enumerate(b))
            summary={m+"_"+tag:code(masks[m][tag][j]) for m in ("first","weakest")
                     for tag in ("hit","calls","other")}
            out["details"].append(dict(panel=panel,probe=event,j=j,last=int(end[5*j]),
                      weakest=int(index[5*j]),direct=code(direct[j*5:j*5+5]),
                      available=code(page[j*5:j*5+5]),**summary))
    assert parent.identity(s)==key


def decide(data):
    t={(x["panel"],x["probe"],x["rule"]):x for x in data["totals"]}
    def gap(k,e,q):
        return t[k,e,"weakest"][q]-t[k,e,"first"][q]
    primary=[(k,e) for k in ("same","shared") for e in ("third_missing","tail_missing")]
    hits=min(gap(k,e,"original") for k,e in primary)
    looks=min(gap(k,e,"origin_go") for k,e in primary)
    costs=max(max(t[k,e,"weakest"][v] for v in ("extra_stale","update_losses")) for k,e in primary)
    lost=max(-gap(k,"clean","pairs") for k in PANELS)
    wins=sum(gap(k,"clean","original")>=8 and gap(k,"clean","value10")>0 for k in TRANSFER)
    spoiled=max(sum((r["first_hit"]==31 and s["first_hit"]==31)
            and not (r["weakest_hit"]==31 and s["weakest_hit"]==31)
            for r,s in zip(rows[0::2],rows[1::2],strict=True))
            for k in PANELS for rows in [
                [r for r in data["details"] if r["panel"]==k and r["probe"]=="clean"]])
    narrow=hits>=160 and looks>=160 and costs<=4 and lost<=4 and spoiled<=4
    return dict(more=hits,looks=looks,harm=costs,pairs_lost=lost,spoiled=spoiled,transfer=wins,
               narrow=int(narrow),broad=int(narrow and wins>=2))
