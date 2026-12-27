"""QUILTR. Reword training cancellations only. Same questions, targets and facts."""
from pathlib import Path
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quilt_cases as prior
from quilt_cases import m,t,r,a,b,c,pin,ARMS,STEPS,PER,COUNT,CONTROL,RANGE,switch,manifest

LEAD=("I will ask later.","Cancel this one.","I am taking this back.","Wait a minute.",
      "No need for that now.","I have other plans.","I withdraw it.","I don't need that now.",
      "Leave it for later.","Pause here.","I've decided against it.","Forget my request.",
      "I changed my mind about it.","That was just practice.","Disregard my last request.",
      "I want to stop here.","No, hold on.","Actually, never mind.","Let's wait.",
      "Drop it for now.","I meant to ask later.","I am not ready yet.","Please halt.","Stop here.")
HALT=("No reply this time.","Do not say a word.","Please remain silent.","Please keep quiet.",
      "Do not give the answer.","Just say nothing.","Don't answer me.","Don't reply to that.",
      "No answer now.","Leave that unanswered.","Stay quiet for now.","Wait without speaking.",
      "Say nothing for now.","I do not want a reply.","Do not respond to me.","Stay silent for now.",
      "Please don't give a reply.","Nothing from you yet.","Do not write anything.","Hold your answer.")
TAIL=tuple(sorted(set((*a.CANCEL,*prior.HUSH,*(" "+x for x in m.CANCEL))),key=lambda v:(-len(v),v)))


def course(i):
    rng=random.Random(1402079+31*i)
    for relations,packet in prior.course(i):
        trials=[]
        for facts,question,intent,site in packet:
            endings=[s for s in TAIL if question.endswith(s)]if intent==1 else []
            if endings and rng.randrange(4):
                tail=rng.choice(LEAD)+" "+rng.choice(HALT)
                question=question[:-len(endings[0])]+" "+tail
            trials.append((facts,question,intent,site))
        yield relations,trials


def matched():
    for i in (1,2,3):
        edits=0
        totals=[0,0]
        unique=set()
        for (a0,p),(a1,q)in zip(prior.course(i),course(i),strict=True):
            assert a0==a1
            for x,y in zip(p,q,strict=True):
                assert x[0]==y[0]and x[2:]==y[2:]
                for j,u in enumerate((x,y)):totals[j]+=len(m.pattern.findall(u[1]))
                if x!=y:
                    edits+=1
                    assert x[2]==1 and x[3]==-1
                    sub=next(s for s in TAIL if x[1].endswith(s))
                    assert y[1].startswith(x[1][:-len(sub)]+" ")
                    unique.add(y[1][1+len(x[1])-len(sub):])
        print("QUILTR",i,"changed",edits,"suffixes",len(unique),"words",*totals)


def audit():
    print("QUILTR held",manifest())
    mq={v[0]for row in m.deck()for v in row[-1]}
    history={row[2]for row in m.deck()}
    bc={v for u,w,*_ in b.deck()for v in u+w}
    challenges={v for d in RANGE for _,q,_,n,e,_ in r.fresh(d)for v in (*q,n,e)}
    switched={v for _,_,seq,*_ in switch()for v in seq}
    for i in (1,2,3):
        work=list(course(i))
        assert len(work)==COUNT and all(len(cards)==8 for cards,_ in work)
        turns=[u for _,pack in work for u in pack]
        live={s for _,s,_,_ in turns}
        trained={msg for account,_,_,_ in turns for msg in account}|live
        clash=Counter((s,y,z)for _,s,y,z in turns)
        assert len({(s,y,z)for s,y,z in clash})==len(live),[(k,y,z)for k,y,z in clash
            if k in {s for s,n in Counter(u[0]for u in clash).items()if n>1}][:5]
        size=max(len(m.pattern.findall(s))for s in trained)
        assert size<=52 and max(map(len,trained))<=256 and not history&trained
        assert all(-1<=z<=len(m.pattern.findall(s))for _,s,y,z in turns)
        print("QUILTR",i,pin(work),len(live),size,sorted(Counter(y for _,_,y,_ in turns).items()))
        for label,held in zip(("quartet","subject","chain","switch"),(mq,bc,challenges,switched)):
            print(label,len(held),len(held&trained),sorted(held&trained)[:3])


if __name__=="__main__":
    matched()
    audit()
