"""Independently reconstruct pairs and assess joint histories. No trained model required."""
from pathlib import Path
from collections import defaultdict
import sys,re,math,itertools,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyswap_public import answer
from test_flyfold_public import MEASURES

METHODS=("ordinary","together","separate","shift")
FAMILIES=("slots","tied")
N=dict(transfer=3,blank=3,six=6,short=3,three=48,four=48,mixed=48,reverse=48,sixpulse=48,rename=48)
ALTS=("separate","shift","sham")
PAIRS=list(itertools.combinations(range(6),2))
SECRET={PAIRS.index(t)for t in ((0,1),(2,4),(3,5))}


def endings():
    def source(held):
        q=[]
        for a,b in itertools.combinations(range(15),2):
            if int(a in SECRET)+int(b in SECRET)!=held or len(set(PAIRS[a])&set(PAIRS[b]))!=1:continue
            for j in sorted(set(range(15))-SECRET-{a,b}):
                for t in range(3):
                    u=[a,b]
                    v=[b,a]
                    u.insert(t,j+15)
                    v.insert(t,j+15)
                    q.append((tuple(u),tuple(v)))
        return q
    r=random.Random(491033)
    a,b=source(0),source(1)
    r.shuffle(a)
    r.shuffle(b)
    known=tuple(sorted(set(range(15))-SECRET))
    z=[]
    for u,v in b[:128]:
        q=tuple(r.sample(known,3))
        z.append((q+u,q+v))
    return b,z


def build(start,stop,rnd,wid,length):
    deck=endings()[0]
    r=random.Random(rnd)
    h=random.Random(wid)
    out=[]
    for l,z in deck[start:stop]:
        head=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(length-3))
        w=([3,4,5]*16 if length==48 else list(range(1,9))*12)
        h.shuffle(w)
        out.append((head+l,head+z,tuple(w)))
    return out


def truth(history):
    return ["".join("abcdef"[answer(j,e)]for e in pair for j in range(6))for pair in history]


def changes(t):
    hs,six=endings()
    new=build(704,768,750719,607941,48)
    assert len(t["events"])==64
    for j,(x,y,w)in enumerate(new):
        assert t["events"][j]==dict(j=j,first="p"+"_".join(map(str,x)),
                       second="p"+"_".join(map(str,y)),width="d"+"".join(map(str,w)))
    ref=truth([(x,y)for x,y,w in new])
    goal={k:ref for k in N}
    goal.update(transfer=truth(hs[:128]),blank=truth(hs[:128]),six=truth(six),short=truth(hs[704:768]))
    return goal


def labels(t,key):
    answers,steps=defaultdict(list),defaultdict(list)
    for z in t["groups"]:
        assert re.fullmatch("[abcdefx]{12}",z["answers"])
        assert z["j"]==len(answers[key(z)])
        answers[key(z)].append(z["answers"])
    for z in t["turns"]:
        assert z["j"]==len(steps[key(z)])
        steps[key(z)].append(z)
    return answers,steps


def measure(gold,ans,steps):
    assert len(gold)==len(ans)
    hit=[a==b for a,b in zip("".join(gold),"".join(ans))]
    assert steps[-1]["good"]==sum(hit)
    last=len(hit)
    for z in steps:
        assert z["good"]==last+z["gain"]-z["drop"]
        assert 0<=z["first"]<=z["drop"]<=last and 0<=z["gain"]<=len(hit)-last
        last=z["good"]
    exact=len(hit)-sum(z["first"]for z in steps)
    assert 0<=exact<=sum(hit)
    changed=sum(t!="abcdef"[j%6]for s in gold for j,t in enumerate(s))
    move=sum(t!="abcdef"[j%6]and t==q for j,(t,q)in enumerate(zip("".join(gold),"".join(ans))))
    return dict(groups=len(gold),right=sum(hit),moved=changed,transfer=move,unchanged=sum(hit)-move,
                 never=exact,ties="".join(ans).count("x"),whole=sum(a==b for a,b in zip(gold,ans)))


def assess(t):
    ref=changes(t)
    key=lambda z:(z["seed"],z["arm"],z["route"])
    by=lambda z:(*key(z),z["panel"])
    answers,events=labels(t,by)
    course=defaultdict(list)
    for z in t["learning"]:course[key(z)].append(z)
    fits={}
    lessons={}
    for z in t["fits"]:
        i,a,r=tag=key(z)
        assert i in (1,2,3)and a in FAMILIES and r in METHODS and tag not in fits
        v=MEASURES[a]
        assert z["n"]==v[0]+7*(r!="ordinary")and z["width"]==7
        assert z["base_mac"]==v[2]and z["link_mac"]==36*(r!="ordinary")
        rows=course.pop(tag)
        assert [q["step"]for q in rows]==list(range(1,513))and rows[-1]["end"]==z["last"]
        for q in rows:
            assert 0<=q["used"]<=96 and 0<=q["right"]<=128
            assert all(math.isfinite(float(q[g]))for g in ("loss","norm","align"))
            assert lessons.setdefault((i,q["step"]),q["shown"])==q["shown"]
        for g in ("scripts","first","course","fit","repeat","checkpoint","resume","weights","last"):
            assert re.fullmatch("[a-f0-9]{64}",z[g])
        fits[tag]=z
    assert not course
    complete={}
    stats={}
    input_ids={}
    for v in t["panels"]:
        i,a,r,n=idx=by(v)
        base=n.split("_")[0]
        assert base in N and key(v)in fits and idx not in complete
        assert n==base or (r=="together" and base in ("mixed","reverse") and n.split("_")[1]in ALTS)
        assert input_ids.setdefault(base,v["data"])==v["data"]
        assert math.isfinite(float(v["loss"]))
        output=answers.pop(idx)
        hist=events.pop(idx)
        assert len(hist)==N[base]+1
        stats[idx]=measure(ref[base],output,hist)
        t["scores"].append(dict(seed=i,arm=a,route=r,panel=n,**stats[idx]))
        complete[idx]=[j for j,s in enumerate(output)if s==ref[base][j]]
    assert not answers and not events
    main={}
    for tag,z in fits.items():
        i,a,r=tag
        assert all((*tag,n)in complete for n in N)
        group=lambda n:set(complete[(*tag,n)])
        together=lambda suffix:len(group("mixed"+suffix)&group("reverse"+suffix))
        q=together("")
        short=len(group("short"))
        reduction=len(group("mixed")-group("rename"))
        lead=min([q-together("_"+x)for x in ("separate","shift")])if r=="together"else -1
        earliest=min(len(group("transfer")),len(group("six")))
        extra=len(group("sixpulse"))
        if r=="together":
            for name in ("mixed","reverse"):
                assert group(name)==group(name+"_sham")
        rec=dict(seed=i,arm=a,route=r,short=short,joint=q,base=earliest,rename=reduction,late=extra,cut=lead)
        t["joint"].append(rec)
        main[tag]=rec
    for i in (1,2,3):
        for a in FAMILIES:
            if not all((i,a,r)in fits for r in METHODS):continue
            z=main[i,a,"together"]
            gap=z["joint"]-max(main[i,a,r]["joint"]for r in ("ordinary","separate","shift"))
            passes=z["base"]>=120 and z["short"]>=56 and z["joint"]>=48 and gap>=10 and z["late"]>=32 and z["rename"]<=1 and z["cut"]>=10
            t["decisions"].append(dict(**z,lead=gap,passed=int(passes)))
        both=[v for v in t["decisions"]if v["seed"]==i]
        if len(both)==2:
            x,y=both
            q=x["joint"]-y["joint"]
            t["family"].append(dict(seed=i,circuit=x["joint"],gru=y["joint"],gain=q,specific=int(x["passed"]and q>=8)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("events","fits","learning","panels","groups","turns"):t[k]=list(table("flycontact",k))
    assess(t)
    for k in ("scores","joint","decisions","family"):assert t[k]==list(table("flycontact",k)),k
    print("FLYCONTACT",len(t["fits"]),len(t["groups"]),t["family"])


if __name__=="__main__":check()
