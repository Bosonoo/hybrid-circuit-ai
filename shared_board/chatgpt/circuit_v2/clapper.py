"""CLAPPER. Privileged ridge readout of the 36 incident choices. Never imported by a policy."""
from pathlib import Path
import sys,time,re,hashlib
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import canticle_cases as c
import report
from loom_counts import buckets,rows

PANELS=c.test.PANELS
ARM=("random","linked")
FEATURE=("word","tri")
VIEWS=("full","cue","stem")
CODES=tuple(c.SCENES)
assert len(CODES)==12 and all(len(q.lessons)==3 for q in c.SCENES.values())


def trial(i):
    classes=np.arange(36)
    practice=[[],[]]
    labels=[]
    for j in range(1,641):
        obj,a,b,other,source=c.plan(i)[j]
        if not source:continue
        code=CODES.index(obj)*3+a
        responses=[]
        for k,arm in enumerate(ARM):
            group=c.train(i,j,arm)
            row,pair=[next(y for y in x if y[2]==c.TALE)for x in group[:2]]
            assert row[0:2]==pair[0:2]and row[3][0]==obj
            clue=(other,source)[k]
            assert row[0].endswith(clue)
            left=row[0][:-len(clue)]
            practice[k].append((row[0],clue.strip(),left))
            lesson=c.SCENES[obj].lessons
            assert [id0 for id0,q in enumerate(lesson)if q[1]in row[1]]==[a]
            responses.append(row[1])
        assert responses[0]==responses[1]and practice[0][-1][-1]==practice[1][-1][-1]
        labels.append(code)
    assert len(labels)==512 and sorted(set(labels))==classes.tolist()
    assert Counter(q[1]for q in practice[0])==Counter(q[1]for q in practice[1])
    hold=[]
    correct=[]
    questions=c.test.deck(i)
    for panel in PANELS:
        for j in range(0,48,4):
            stem,forms=questions[j][2:4]
            assert all(x[2:4]==(stem,forms)for x in questions[j:j+4])
            obj=questions[j][1][0][0]
            for n,line in enumerate(forms[panel]):
                assert line.startswith(stem)
                hold.append((line,line[len(stem):].strip(),stem))
                correct.append(CODES.index(obj)*3+n)
    assert all(set(correct[k:k+36])==set(range(36))for k in range(0,108,36))
    assert set(x[0]for x in hold).isdisjoint(q[0]for subset in practice for q in subset)
    return practice,labels,hold,correct


def vocab(line,mode):
    words=re.findall("[a-z]+",line.lower())
    if mode=="word":return Counter(words)
    return Counter((" "+w+" ")[j:j+3]for w in words for j in range(len(w)))


def ridge(course,tests,kind,y):
    train=[vocab(s,kind)for s in course]
    keys={s:j for j,s in enumerate(sorted(set().union(*train)))}
    def matrix(collection):
        v=np.zeros((len(collection),len(keys)))
        for j,row in enumerate(collection):
            for word,n in row.items():
                if word in keys:v[j,keys[word]]=n
        return v
    x=matrix(train)
    a=matrix([vocab(s,kind)for s in tests])
    regular=x@x.T+np.eye(len(train))
    weights=x.T@np.linalg.solve(regular,y)
    assert np.max(np.abs(x.T@(x@weights-y)+weights))<1.e-7
    return a@weights,len(keys)


def pick(s):
    k=int(s.argmax())
    close=np.count_nonzero(abs(s-s[k])<=1.e-8)
    return k if close==1 else -1


def totals(observations):
    summary=[]
    for key,g in buckets(observations,"seed","feature","view","panel","arm").items():
        i,feature,view,panel,arm=key
        assert len(g)==36 and sorted(x["actual"]for x in g)==list(range(36))
        for method in ("all","given"):
            y=[r["actual"]==r[method]for r in g]
            trip=sum(all(y[j:j+3])for j in range(0,36,3))
            assert all(len({r["actual"]//3 for r in g[j:j+3]})==1 for j in range(0,36,3))
            if view=="stem":assert not trip
            if method=="given":assert all(x[method]<0 or x[method]//3==x["actual"]//3 for x in g)
            summary.append(dict(seed=i,feature=feature,view=view,panel=panel,arm=arm,method=method,
                 n=len(g),hit=sum(y),triples=trip,ties=sum(r[method]<0 for r in g)))
    dif=[]
    for k,v in buckets(summary,"seed","feature","view","panel","method").items():
        seed,feat,view,panel,method=k
        a,b=v
        assert (a["arm"],b["arm"])==ARM
        diff=b["hit"]-a["hit"]
        if view=="stem":assert diff==0
        dif.append(dict(seed=seed,feature=feat,view=view,panel=panel,method=method,
                   random=a["hit"],linked=b["hit"],gain=diff,triples=b["triples"],
                   criterion=int(diff>=9 and b["hit"]>=30 and b["triples"]>=8)))
    return dict(summary=summary,differences=dif)


def run():
    records=defaultdict(list)
    scripts={k:hashlib.sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()
             for k in ("clapper","canticle_cases","storyfork_cases","brocade_events","brocade_cases","patchwork_cases")}
    for i in (1,2,3):
        start=time.monotonic()
        x,y,h,gold=trial(i)
        hot=np.eye(36)[y]
        for f in FEATURE:
            for index,view in enumerate(VIEWS):
                for k,a in enumerate(ARM):
                    course=[r[index]for r in x[k]]
                    tasks=[r[index]for r in h]
                    z,d=ridge(course,tasks,f,hot)
                    fields=dict(seed=i,feature=f,view=view,arm=a)
                    records["fits"].append(dict(**fields,n=len(course),unique=len(set(course)),columns=d,
                        code=c.pin(scripts),training=c.pin((course,y)),held=c.pin((tasks,gold)),engine=str(np.__version__)))
                    for j,(s,t) in enumerate(zip(z,gold,strict=True)):
                        base=t//3*3
                        choice=pick(s[base:base+3])
                        records["items"].append(dict(**fields,panel=PANELS[j//36],j=j%36,actual=t,
                                              all=pick(s),given=-1 if choice<0 else base+choice))
        elapsed=time.monotonic()-start
        assert elapsed<300
        print("CLAPPER",i,len(x[0]),len(h),round(elapsed,2))
    records.update(totals(records["items"]))
    for key,vals in records.items():
        for j in range(0,len(vals),480):
            report.output(f"clapper_{key}_{j//480+1:03d}.csv",vals[j:j+480])
    verify()


def verify():
    x=list(rows("items","clapper"))
    q=totals(x)
    assert len(x)==3888 and len(list(rows("fits","clapper")))==36
    for k,v in q.items():assert list(rows(k,"clapper"))==v
    print("CLAPPER verified 36 fits and",len(x),"judgements")


def check():
    assert pick(np.array([1.,1.-9.e-9,0.]))==-1 and pick(np.array([1.,1.-2.e-8,0.]))==0
    for kind in FEATURE:
        score,n=ridge(["ape cat","bad dog"],["kite","ape","ape cat"],kind,np.eye(2))
        assert pick(score[0])==-1 and pick(score[1])==pick(score[2])==0
    for i in (1,2,3):
        v=trial(i)
        print("CLAPPER audit",i,c.pin(v),len(set(v[1])))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    {"check":check,"run":run,"verify":verify}[sys.argv[1]]()
