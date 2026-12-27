"""Directly examine current word contacts on verified 52M Mixed models.

Reinsert a donor only at the lexical part of the input. Keep the rest of
the message, positions, all spelling and address bits, and both queries.
"""
from pathlib import Path
import sys, time, shutil, random, gc, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mixing_studio as studio
import brocade_cases as cases
from mixing_studio import torch,u,sha,fingerprint
from masquerade_counts import PANELS,MODES,pin,NAME,references,grade,decision,verify
from loom_scores import export


def assignment(i,panel,j,roles,draw,mode):
    persons=sorted([s[1]for s in roles])
    places=sorted([s[2]for s in roles])
    assert len(set(persons+places))==4
    if not draw:return {s:s for s in persons+places}
    rng=random.Random(2280391+193*i+37*(j//4)+draw+int(panel=="values")*137)
    a=rng.sample(sorted(set(cases.PEOPLE)-set(persons)),2)
    b=rng.sample(sorted(set(cases.SITES)-set(places)),2)
    if mode=="crossed":a,b=b,a
    if mode=="people":b=places
    if mode=="places":a=persons
    return dict(zip(persons+places,a+b,strict=True))


def locate(s,word):
    occurrence=[j for j,v in enumerate(s)if v==word]
    assert len(occurrence)==1, (word,len(occurrence))
    return occurrence[0]


def panel(talk,i,panel,mode,k,ref,reverse):
    net=talk.net
    s=talk.surface
    deck=cases.exam(i,panel)
    order=list(range(len(deck)))
    if reverse:order.reverse()
    samples=[deck[j]for j in order]
    lines=[p[0]for p,*_ in samples]
    assert all(len(p)==1 for p,*_ in samples)
    x,words,valid=s.lines(lines)
    base=x.clone()
    loc=[]
    for j,(p,q,roles,follow,tag),features in zip(order,samples,x,strict=True):
        raw=[w for w,_ in s.parse(p[0])]
        m=assignment(i,panel,j,roles,k,mode)
        if mode!="origin":
            for n,w in enumerate(raw):
                if w in m:features[n,:u.m.BODY]=s.word(m[w])[:u.m.BODY]
        loc.append([(locate(raw,obj),-1) for obj,actor,site in roles])
        for a,(_,actor,site) in enumerate(roles):
            # A person normally occurs twice. The edges are in different clauses.
            idx=[b for b,w in enumerate(raw)if w==actor]
            assert len(idx)==2
            def sentence(n):return sum(int(base[len(loc)-1,b,u.m.BODY+2])for b in range(n+1))
            thing=loc[-1][a][0]
            nearby,=[b for b in idx if sentence(b)==sentence(thing)]
            venue=locate(raw,site)
            fromperson,=[b for b in idx if sentence(b)==sentence(venue)]
            assert nearby!=fromperson
            loc[-1][a]=(thing,nearby)
            loc[-1].append((fromperson,venue))
    assert torch.equal(base[:,:,u.m.BODY:],x[:,:,u.m.BODY:])
    if mode in ("identity","origin"):assert torch.equal(base,x)
    bank,_,(prob,_,_)=u.contact(net.floor,net.floor.initial(len(lines)),(x,words,valid))
    distribution=torch.cat((prob,1.-prob.sum(-1,keepdim=True)),2)
    ij=torch.tensor(loc)
    b=torch.arange(len(ij))[:,None]
    rate=distribution[b,ij[:,:,0]]
    strength=rate.gather(2,ij[:,:,1,None])
    edges=((strength==rate.amax(-1,keepdim=True))&((rate==strength).sum(-1,keepdim=True)==1)).squeeze(2)
    assert edges.shape==(48,4)
    scored=[]
    for index,task in enumerate(("holder","place"),1):
        heard=[z[1][task]for z in samples]
        seen=s.lines(heard)
        pos=torch.tensor([locate([w for w,_ in s.parse(text)],z[2][0][0])
                          for z,text in zip(samples,heard,strict=True)])
        after,(signals,route),(_,focus,query)=u.contact(net.floor,bank,seen)
        assert torch.isfinite(after).all() and torch.isfinite(route).all()
        goal=seen[1][torch.arange(len(ij)),pos,:u.m.ADDR]/math.sqrt(u.m.ADDR)
        _,paths=net.floor.return_signal(bank,goal,route)
        supplied=u.F.normalize(paths[:,index-1,:u.WIDTH],dim=-1,eps=.05)
        natural=signals[:,index*u.WIDTH:(index+1)*u.WIDTH]
        def correct(view):
            effort=view@s.book.t()
            check=effort.topk(2,dim=2)
            result=[]
            for m,z in enumerate(samples):
                target=list(talk.lex.ids(z[2][0][index]))
                assert len(target)<=u.WIDTH
                ids=(target+[3])[:u.WIDTH]
                win=check.indices[m,:len(ids),0].tolist()==ids
                tie=check.values[m,:len(ids),0].eq(check.values[m,:len(ids),1]).any()
                result.append(int(win and not tie))
            return result
        ok=focus.gather(1,pos[:,None]).eq(focus.amax(1,keepdim=True))&(
            focus.eq(focus.amax(1,keepdim=True)).sum(1,keepdim=True)==1)
        scored.append((ok.view(-1).int().tolist(),correct(natural),correct(supplied)))
    result=[]
    for ix,j in enumerate(order):
        prev=ref[i,panel,j]
        first,unused,second,other=map(int,edges[ix].tolist())
        a,v,sv=[e[ix]for e in scored[0]]
        b,w,sw=[e[ix]for e in scored[1]]
        both=prev["facts"]
        result.append(dict(seed=i,panel=panel,j=j,mode=mode,draw=k,first=first,second=second,
             edges=first*second,four=first*unused*second*other,item1=a,item2=b,
             spelling1=v,spelling2=w,signals=v*w,supply1=sv,supply2=sw,supplied=sv*sw,
             answer1=prev["holder"],answer2=prev["place"],delivered=both,
             heldback=v*w*(1-both),rescued=both*(1-v*w),line=pin(samples[ix]),previous=prev["proof"],
             state=fingerprint({"bank":bank[ix],"p":prob[ix]})))
    return sorted(result,key=lambda x:x["j"])


@torch.no_grad()
def run(home,reverse):
    start=time.monotonic()
    ref=references()
    data=[]
    runs=[]
    for i in ((3,2,1)if reverse else (1,2,3)):
        assert shutil.disk_usage(home).free>17*2**30
        talk=studio.load_model(home,i,"mixed")
        meta=studio.evidence(i,"mixed")
        talk.surface.mem={}
        tests=[(p,m,k)for p in PANELS for m,k in MODES]
        if reverse:tests.reverse()
        for p,m,k in tests:
            data.extend(panel(talk,i,p,m,k,ref,reverse))
        assert fingerprint(talk.net.state_dict())==meta["model"]
        runs.append(dict(seed=i,actor=meta["model"],source=sha(Path(__file__)),earlier=meta["exam"]))
        del talk
        gc.collect()
        assert time.monotonic()-start<1200
    return dict(items=sorted(data,key=lambda r:(r["seed"],r["panel"],r["mode"],r["draw"],r["j"])),
                runs=sorted(runs,key=lambda r:r["seed"]))


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path(sys.argv[1])
    assert root==root.resolve()
    a=run(root,False)
    b=run(root,True)
    assert a==b
    a["summary"],a["decision"]=grade(a["items"])
    export(a,NAME)
    verify()


if __name__=="__main__":
    main()
