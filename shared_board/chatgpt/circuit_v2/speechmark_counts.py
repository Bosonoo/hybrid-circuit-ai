"""SPEECHMARK. Verify all public command decisions, separability and paired errors."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from voiceprint import measure,right,rows,pin,EVAL,buckets,unpack
from speechmark_cases import BLOCKS,VARY,prompts,cards,design,audit
import chorus_cases as check

ARMS=("together","voice","verb","linked","apart","permuted")
RAW=("runs","commands")
CHANGES=(("original","noun"),("original","explicit"),("noun","plain"),
         ("explicit","plain"),("original","continue"),("noun","persist"))


def rates(block):
    votes={}
    for row in block:
        j=row["j"]
        assert pin(prompts(j)[row["index"]])==row["text"]
        assert row["pieces"]>0 and row["gap"]>=0 and 0<=row["decision"]<=3
        key=(j,prompts(j)[row["index"]])
        assert key not in votes
        votes[key]=(row["decision"],row["gap"],row["lead"])
    assert len(votes)==4480
    return votes


def check_reference(i,a,votes):
    baseline={}
    for r in rows("items","chorus"):
        if r["arm"]==a and r["seed"]==i and r["panel"]=="new":baseline[r["index"]]=unpack(r)
    assert len(baseline)==len(BLOCKS)
    err=0
    for j in range(len(BLOCKS)):
        for (pos,n),*rest in design(j):
            key=cards(j)["original",pos,n]
            old=baseline[j][n][pos]
            new=votes[j,key]
            assert old[0]==new[0]
            err=max(err,abs(old[1]-new[1]),abs(old[2]-new[2]))
    return err


def prior(i,a):
    # Original retrospective observation on the two full new-command sets.
    result=[]
    for name,source in (("confirm",check.prior),("new",check)):
        t=Counter();wrong=Counter()
        for row in rows("items","chorus"):
            if row["arm"]!=a or row["seed"]!=i or row["panel"]!=name:continue
            prog=source.held(*source.KEYS[row["index"]])
            assert row["text"]==pin(prog)
            y=unpack(row)
            for r,(_,m,p)in enumerate(EVAL):
                if m!=2:continue
                for n in range(4):
                    text=prog[r][n].split('"')[1::2][1-n//2].rstrip('.,')
                    assert source.COMMANDS[2][p][n%2]==text
                    t[p,n%2]+=1
                    wrong[p,n%2]+=int(y[n][r][0]!=n%2)
        assert len(t)==4 and set(t.values())=={320}
        for (p,label),n in sorted(t.items()):
            result.append(dict(seed=i,arm=a,panel=name,slot=p,wait=label,n=n,
                wording=pin(source.COMMANDS[2][p][label]),errors=wrong[p,label]))
    return result


def score(votes,version):
    cases=defaultdict(dict);comparisons={}
    for j in range(len(BLOCKS)):
        for (pos,n),key,signs,p,b in design(j):
            sentence=cards(j)[version,pos,n]
            x=votes[j,sentence]
            assert signs not in cases[key] and right(*signs)==1-2*(n%2)
            cases[key][signs]=x
            comparisons[j,pos,n]=(sentence,x[0]!=n%2,p,b,x[2])
    groups={k:measure(v)for k,v in cases.items()}
    assert len(groups)==160
    history=defaultdict(list)
    for (f,o,v,m),out in groups.items():history[f,o].append(out)
    assert len(history)==40 and all(len(g)==4 for g in history.values())
    complete={k for k,g in history.items()if all(q["exact"]for q in g)}
    exact={k for k,g in groups.items()if g["exact"]}
    def kinds(p,b):
        return sum(int(err)for _,err,q,c,_ in comparisons.values() if (p,b)==(q,c))
    fields={k:sum(g[k]for g in groups.values())for k in ("both","quiet","miss","other","agreement","opposed","reverse")}
    return dict(groups=len(groups),exact=len(exact),complete=len(complete),**fields,active=kinds(1,-1),
                inactive=kinds(0,-1),go=kinds(1,1),other_go=kinds(0,1)),comparisons,exact,complete


def paired(left,right):
    x,a,g,whole=left
    y,b,t,recent=right
    fixed=lost=stable=irrelevant=drop=0
    gain=0
    for k,(msg,bad,p,sign,lead)in a.items():
        text,failed,q,label,new=b[k]
        assert p==q and sign==label
        if msg==text:
            assert bad==failed and lead==new
            stable+=1
        if p and sign==-1:
            fixed+=bad and not failed
            lost+=failed and not bad
            gain+=new-lead
        if not p and sign==-1:
            irrelevant+=failed and not bad
            drop+=bad and not failed
    assert fixed-lost==x["active"]-y["active"]
    assert drop-irrelevant==x["inactive"]-y["inactive"]
    return dict(stable=stable,repaired=fixed,spoiled=lost,net=fixed-lost,lead=gain,unrelated=irrelevant,
        unrelated_fixed=drop,new_groups=len(t-g),lost_groups=len(g-t),new_whole=len(recent-whole),
        lost_whole=len(whole-recent))


def gate(change):
    main=change["original","explicit"]
    secondary=change["noun","plain"]
    noun=abs(change["original","noun"]["net"])
    passed=int(main["net"]>=max(80,2*noun)and secondary["net"]>=40 and main["unrelated"]<=8
               and main["new_groups"]-main["lost_groups"]>=20)
    return dict(improved=main["net"],reword=noun,replication=secondary["net"],secondary=main["unrelated"],
                extra=main["new_groups"]-main["lost_groups"],supports=passed)


def total(data):
    out=defaultdict(list)
    ds=buckets(data["commands"],"seed","arm")
    assert data["runs"]and len(ds)==len(ARMS)*len(data["runs"])
    for r in data["runs"]:
        i=r["seed"]
        assert r["deck"]==audit()and r["commands"]==pin([v for v in data["commands"]if v["seed"]==i])
        drifts=[]
        for a in ARMS:
            votes=rates(ds[i,a])
            drifts.append(check_reference(i,a,votes))
            out["original"].extend(prior(i,a))
            scores={v:score(votes,v)for v in VARY}
            for v,(s,*_)in scores.items():out["summary"].append(dict(seed=i,arm=a,variant=v,**s))
            changes={(b,v):paired(scores[b],scores[v])for b,v in CHANGES}
            for (b,v),u in changes.items():out["changes"].append(dict(seed=i,arm=a,base=b,variant=v,**u))
            out["gates"].append(dict(seed=i,arm=a,primary=int(a=="linked"),**gate(changes)))
        assert max(drifts)==r["drift"]
    return out


def verify():
    data={k:list(rows(k,"speechmark"))for k in RAW}
    for k,v in total(data).items():assert v==list(rows(k,"speechmark")),k
    for v in rows("gates","speechmark"):print("SPEECHMARK",*v.values())


if __name__=="__main__":verify()
