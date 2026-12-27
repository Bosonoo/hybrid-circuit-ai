"""ORBITMAP. Geometry of 23 public symbol embeddings in the frozen 52M checkpoint.
Python with NumPy. The private measurement command also needs CPU torch and the tokenizer.
No activation, prompt, training example or model parameter is exported.
"""
from pathlib import Path
from collections import defaultdict
import sys,random,math,hashlib,json,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import tramline_cases as t
from test_carriage_public import rows

ARMS=("baseline","anchor","combined")
ROLES=("output","input","service")
N=23
SHUFFLES=999
SALT=9539194
PAIRS=[(j,k)for j in range(N)for k in range(j+1,N)]


def ring():
    r=random.Random(t.c.SALT)
    order=r.sample(range(N),N)
    offset=r.sample(range(N),N)
    stops=[order.index(k)for k in range(N)]
    for split in t.seats():
        for x,y,z in split:assert (stops[x]+offset[y])%N==stops[z]
    return stops,offset


def distances(pos):
    assert sorted(pos)==list(range(N))
    return [min((pos[x]-pos[y])%N,(pos[y]-pos[x])%N)for x,y in PAIRS]


def maps(positions):
    gen=random.Random(SALT)
    trials=[positions]+[gen.sample(positions,N)for _ in range(SHUFFLES)]
    ds=np.array([distances(p)for p in trials],np.int64)-1
    assert ds.shape==(1000,253)
    codes=ds+np.arange(len(trials))[:,None]*11
    assert (np.bincount(codes.ravel())==N).all()
    return codes


def measure(vec,codes):
    y=np.asarray(vec,dtype=float)
    assert y.shape==(253,)and np.isfinite(y).all()and np.abs(y).max()<=1.000001
    weights=np.broadcast_to(y-y.mean(),codes.shape)
    total=(weights[0]**2).sum()
    assert total>1.e-15
    by_dist=np.bincount(codes.ravel(),weights=weights.ravel()).reshape(-1,11)/N
    observed=N*(by_dist**2).sum(1)/total
    assert observed.min()>=0. and observed.max()<1.000001
    correct=observed[0]
    null=observed[1:]
    return dict(fraction=round(float(correct),10),q99=round(float(np.quantile(null,.99)),10),
                control=round(float(null.mean()),10),exceed=int(np.sum(null>=correct)),
                permuted=len(null),levels=','.join(format(x+y.mean(),'.8f')for x in by_dist[0]))


def similarities(x):
    assert len(x)==N
    q=x.astype(np.float64)
    q-=q.mean(0)
    lengths=np.linalg.norm(q,axis=1,keepdims=True)
    assert (lengths>1.e-12).all()
    q/=lengths
    C=q@q.T
    return [round(float(C[j,k]),11)for j,k in PAIRS]


def numeric(tables):
    stops,line=ring()
    groups=defaultdict(list)
    for q in tables["pairs"]:groups[(int(q["seed"]),q["arm"],q["role"])].append(q)
    members={(int(q["seed"]),q["arm"]):q for q in tables["runs"]}
    assert len(members)==len(tables["runs"])and members
    result=defaultdict(list)
    layout={r:maps(line if r=="service"else stops)for r in ROLES}
    samples=defaultdict(dict)
    prior={(int(q["seed"]),q["arm"]):q for q in rows("writers","wayfarer")}
    ids=sorted(set(i for i,a in members))
    assert set(ids)<={1,2,3}and len(members)==len(ids)*3
    for i in ids:
        for a in ARMS:
            run=members[i,a]
            assert run["whole"]==prior[i,a]["whole"]
            assert int(run["size"])==52464160 and int(run["width"])==640
            assert int(run["offset"])>=0 and run["layout"]==members[i,"baseline"]["layout"]
            assert int(run["pieces"])in range(23,47)and int(run["distinct"])<=N
            for role in ROLES:
                if role=="service"and int(run["distinct"])<N:continue
                part=groups.pop((i,a,role))
                assert [(int(q["j"]),int(q["k"]))for q in part]==PAIRS
                assert [int(q["d"])for q in part]==(layout[role][0]+1).tolist()
                y=np.array([float(q["cosine"])for q in part])
                summary=measure(y,layout[role])
                out=dict(seed=i,arm=a,role=role,**summary)
                samples[i,role][a]=out
                result["geometry"].append(out)
        for role in ROLES:
            block=samples[i,role]
            if not block:continue
            before,anchor,new=[block[v]for v in ARMS]
            gain=round(new["fraction"]-before["fraction"],10)
            change=round(new["fraction"]-anchor["fraction"],10)
            passed=int(new["fraction"]>=.40 and gain>=.25 and new["fraction"]>new["q99"])
            result["decision"].append(dict(seed=i,role=role,baseline=before["fraction"],anchor=anchor["fraction"],
                combined=new["fraction"],gain=gain,difference=change,q99=new["q99"],exceed=new["exceed"],
                evidence=passed,variety=int(change>=.15)))
    assert not groups
    return result


def score(src,out,fast,seeds):
    import torch
    import seafold_wire as w
    from worldschool_balance import encoder
    import study_twin
    import report
    assert src.resolve()==src and len(seeds)==len(set(seeds))and set(seeds)<={1,2,3}
    assert shutil.disk_usage(out).free>=17*2**30
    study_twin.valid(out,fast)
    ids=encoder(src)
    stops,line=ring()
    places=[list(ids(" "+x))for x in t.LETTERS]
    services=[list(ids(" "+x.lower()))for x in t.LETTERS]
    assert all(len(z)==1 for z in places)and all(1<=len(z)<=2 for z in services)
    roles=dict(output=t.stations(ids),input=[x[0]for x in places],service=[x[-1]for x in services])
    assert all(len(set(roles[k]))==N for k in ("output","input"))
    unique=len(set(roles["service"]))
    raw=defaultdict(list)
    for i in seeds:
        start=time.monotonic()
        root=src/f"v2seafoldcourse{i}"
        info=w.prepare(root,"cpu")
        assert info["weights"]==w.PARENTS[i-1]
        net=w.build(root,info,"cpu")
        assert w.flat(net)==info["weights"]and net.embedding.weight.shape==(4096,640)
        order=[(name,tuple(p.shape),p.numel())for name,p in net.named_parameters()]
        assert sum(p[2]for p in order)==w.AMOUNT
        at,=[j for j,x in enumerate(order)if x[0]=="base.embedding.weight"]
        offset=sum(z[2]for z in order[:at])
        def block(path):
            f=path if isinstance(path,bytes)else path.read_bytes()
            assert len(f)==w.AMOUNT*4
            d=np.frombuffer(f,dtype="<f4",count=4096*640,offset=offset*4).reshape(4096,640).copy()
            assert np.isfinite(d).all()
            return d,hashlib.sha256(f).hexdigest()
        for a in ARMS:
            if a=="baseline":
                X,digest=block(root/"initial.f32")
                assert digest==info["weights"]and np.array_equal(net.embedding.weight.detach().numpy(),X)
            else:
                folder=out/f"v2wayfarer{i}"/a
                assert folder.resolve()==folder
                g,h=[w.read(folder/(k+".json"))["proof"]for k in ("exam","repeat")]
                assert g==h and g["ref"]["parent"]==info["weights"]
                X,digest=block(study_twin.twin(out,fast,folder/"writer.f32"))
                assert g["ref"]["whole"]==digest
            raw["runs"].append(dict(seed=i,arm=a,whole=digest,layout=w.stamp(order),offset=offset,size=w.AMOUNT,
                width=640,script=w.digest(Path(__file__)),tokens=w.stamp([roles,services]),pieces=sum(map(len,services)),
                distinct=unique,graph=t.DECK,shuffle=SALT))
            for role,counts in roles.items():
                if role=="service"and unique<N:continue
                sims=similarities(X[counts])
                steps=distances(line if role=="service"else stops)
                for (j,k),sim,d in zip(PAIRS,sims,steps,strict=True):
                    raw["pairs"].append(dict(seed=i,arm=a,role=role,j=j,k=k,d=d,cosine=sim))
            assert time.monotonic()-start<1800
        del net
    raw.update(numeric(raw))
    for name,values in raw.items():
        for j in range(0,len(values),759):
            report.output(f"orbitmap_{name}_{j//759+1:03d}.csv",values[j:j+759])
    for q in raw["decision"]:print(q)


def fixtures():
    s,l=ring()
    assert distances(s)!=distances(l)
    angle=np.arange(23)*2*np.pi/23
    xy=np.stack([np.cos(angle),np.sin(angle)],1)[s]
    good=measure(similarities(xy),maps(s))
    assert good["fraction"]==1 and good["exceed"]==0
    assert measure(similarities(xy),maps(l))["fraction"]<.4
    center=np.array([4.,-6.])
    assert similarities(xy+center)==similarities(xy)
    try:similarities(np.zeros((23,3)))
    except AssertionError:pass
    else:raise ValueError("constant accepted")
    print("ORBITMAP synthetic ring, reassignment, centering and zero tests passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1]in ("test","check"):
        fixtures()
        if sys.argv[1]=="test":
            t1={k:rows(k,"orbitmap")for k in ("runs","pairs")}
            for name,values in numeric(t1).items():
                assert [{k:str(x)for k,x in z.items()}for z in values]==rows(name,"orbitmap")
            print("ORBITMAP",len(t1["runs"]),"models and",len(t1["pairs"]),"distinct roles/pairs checked")
    else:score(*map(Path,sys.argv[1:4]),list(map(int,sys.argv[4:])))
