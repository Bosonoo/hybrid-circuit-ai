"""RAILPASS. Fixed paired continuations using known edges only. Public score recovery."""
from pathlib import Path
from collections import defaultdict
import itertools,functools,random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
from test_propername_public import table
KEEP=("frozen","separate","self","list")
FAMILIES=("rc","gru")
STEPS=512
N=920
LEGS=32
TESTS=("self","list")
RAW=("attempts","training","ordinary","routes")
OUT=("scores","goals","summary")


@functools.lru_cache(None)
def course():
    p=c.deck()[0]
    by=defaultdict(list)
    for j,(s,q,a)in enumerate(p):by[s].append(j)
    rng=random.Random(820431)
    examples=[[rng.choice(by[d])for _,_,d in p]for _ in range(STEPS)]
    assert all(p[j][0]==stop for row in examples for (_,_,stop),j in zip(p,row,strict=True))
    return examples


@functools.lru_cache(None)
def cards():
    f=c.deck()[1]
    rng=random.Random(7514209)
    start=[a for a,_,_ in f for _ in range(8)]
    orders=[[b for _,b,_ in f for _ in range(8)],[x for _ in f for x in rng.sample(range(23),8)]]
    for _ in range(LEGS-2):orders.append([rng.randrange(23)for _ in range(N)])
    assert len(start)==N and len(set(zip(start,*orders[:2])))==N
    assert not set(zip(start,orders[0])).intersection((a,b)for i in (0,2)for a,b,_ in c.deck()[i])
    return start,orders


@functools.lru_cache(None)
def truth():
    start,orders=cards()
    answers=[]
    table={(x,b):y for part in c.deck()for x,b,y in part}
    for col in orders:
        start=[table[x,y]for x,y in zip(start,col,strict=True)]
        answers.append(start)
    return answers


def panel(seq,tag,ordinary):
    assert len(seq)==LEGS
    previous=[True]*N
    allright=[True]*N
    rows=[]
    failed=0
    for j,(r,expected)in enumerate(zip(seq,truth(),strict=True)):
        choices=[c.SYMBOLS.index(v)for v in r["output"].replace(".","")]
        assert len(choices)==N and c.code(choices)==r["output"] and r["leg"]==j+1
        if not j:assert choices==[c.SYMBOLS.index(v)for v in ordinary.replace(".","")for _ in range(8)]
        current=[x==y for x,y in zip(choices,expected,strict=True)]
        chain=[a and b for a,b in zip(current,allright,strict=True)]
        lost=sum(allright)-sum(chain)
        failed+=lost
        rows.append(dict(**tag,leg=j+1,n=N,endpoint=sum(current),chain=sum(chain),first_failure=lost,
            fixed=sum(x and not y for x,y in zip(current,previous,strict=True)),
            spoilt=sum(y and not x for x,y in zip(current,previous,strict=True)),ties=choices.count(23)))
        allright,previous=chain,current
    assert sum(allright)+failed==N
    return rows


def summary(rs,t):
    learner,seed,arm=rs
    tag=dict(learner=learner,seed=seed,arm=arm)
    def match(row):return all(row[k]==v for k,v in tag.items())
    tests=[r for r in t["ordinary"]if match(r)]
    assert len(tests)==3
    accurate=[]
    for j,(d,k)in enumerate(zip(tests,c.SETS,strict=True)):
        assert k==d["deck"]
        goals=c.labels("rc")[j]
        vals=[c.SYMBOLS.index(z)for z in d["choices"].replace(".","")]
        assert len(vals)==len(goals)and c.code(vals)==d["choices"]
        accurate.append(sum(x==y for x,y in zip(vals,goals,strict=True)))
    outcomes={}
    for method in TESTS:
        group=[r for r in t["routes"]if match(r)and r["test"]==method]
        panel_rows=panel(group,dict(**tag,test=method),tests[1]["choices"])
        t["scores"].extend(panel_rows)
        for j in (2,8,16,32):
            outcomes[method+str(j)]=panel_rows[j-1]["chain"if method=="self"else"endpoint"]
    return dict(**tag,**dict(zip(c.SETS,accurate,strict=True)),**outcomes)


def check(t):
    key=lambda q:(q["learner"],q["seed"],q["arm"])
    first={(q["arm"],q["seed"]):q for q in table("grover","results")}
    source={(q["arm"],q["seed"]):q for q in table("grover","fits")}
    trials={key(q):q for q in t["attempts"]}
    assert len(trials)==len(t["attempts"])
    grades={}
    histories=defaultdict(list)
    for r in t["training"]:histories[key(r)].append(r)
    assert set(histories)<=set(trials)
    fixture=c.seal(course())
    for k,r in trials.items():
        family,i,a=k
        assert family in FAMILIES and i in (1,2,3)and a in KEEP
        assert r["base"]==source[k[:2]]["again"]
        if r["trained"]:
            assert a!="frozen"and r["course"]==fixture
            assert len(histories[k])==STEPS
            for j,n in enumerate(histories[k],1):
                assert n["step"]==j and float(n["loss"])>=0 and float(n["size"])>=0
                assert 0<=n["a"]<=300 and 0<=n["b"]<=300
        if r["repeated"]:
            assert r["routes"]==c.seal(cards())
            assert a=="frozen"or r["trained"]and r["restart"]==10
            x=summary(k,t)
            base=first[k[:2]]
            if a=="frozen":assert all(x[u]==base[u]for u in c.SETS)
            x["old"]=int(all(100*(base[u]-x[u])<=2*len(v)for u,v in zip(c.SETS,c.deck(),strict=True)))
            x["continue_ok"]=int(x["old"]and 10*x["self2"]>=9*N and 10*x["self8"]>=8*N and 4*x["self32"]>=3*N)
            x["list_ok"]=int(x["old"]and all(10*x["list"+str(j)]>=8*N for j in (2,8,16,32)))
            t["goals"].append(x)
            grades[k]=x
    for f,a in itertools.product(FAMILIES,KEEP):
        if not all((f,i,u)in grades for i in (1,2,3)for u in ("frozen","separate",a)):continue
        for method,name in zip(TESTS,("continue_ok","list_ok"),strict=True):
            field=method+"32"
            wins=sum(grades[f,i,a][name]for i in range(1,4))
            m={}
            for baseline in ("frozen","separate"):
                diff=[grades[f,i,a][field]-grades[f,i,baseline][field]for i in range(1,4)]
                m[baseline+"_total"]=sum(diff)
                m[baseline+"_low"]=min(diff)
                m[baseline+"_margin"]=int(10*sum(diff)>=3*N and 100*min(diff)>=-2*N)
            t["summary"].append(dict(learner=f,arm=a,test=method,seeds=wins,**m,
                 gain=int(wins==3 and m["frozen_margin"]and m["separate_margin"])))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for name in RAW:t[name]=list(table("railpass",name))
    assert t["attempts"]
    check(t)
    for name in OUT:assert t[name]==list(table("railpass",name)),name
    print("RAILPASS",len(t["attempts"]),len(t["goals"]),[r for r in t["summary"]if r["gain"]])
