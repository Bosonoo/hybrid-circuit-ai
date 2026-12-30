"""TIDEWAY. Outward-rounded answer certificates for all 36 two-trade types.

A grouped trajectory has one state per distinguished site plus one uniform
inactive class. A count interval includes the limiting mean at infinity.
Only an exact integer comparison against 1e-6 can certify a positive answer.
"""
from decimal import Decimal as D, localcontext
from pathlib import Path
import hashlib
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as b
import pairwire_stress as pair
from pinwire_certify import guard,models,parse,old,library
from pinwire_reference import model_weights

S=b.S
SCALE=10**12


def plan(item):
    # The last value of "contact" is the inactive site in every frame.
    owner,a,c,r,t,_=item
    d=1+max(a+c+(0,))
    scenario=[]
    labels=[owner]
    for k,(edge,flag) in enumerate((((),0),(a,r),(c,t))):
        q=[(k==0 and j==0,j in edge,k==0,k>0 and bool(flag),
            k>0 and not flag,False) for j in range(d+1)]
        scenario.extend([tuple(tuple(b.ONE if v else b.ZERO for v in row) for row in q)]*3)
        scenario.append(tuple([(b.ZERO,)*5+(b.ONE,)]*(d+1)))
        if k:
            if flag and owner in edge:owner=sum(edge)-owner
            labels.append(owner)
    assert len(scenario)==12 and len(labels)==3 and d<=5
    return scenario,tuple(labels)


def grouped(state,lo,hi):
    d=len(state)-1
    assert 1<=d<=5 and lo>d and (hi==0 or hi>=lo)
    # The mean is monotone in each independent site score. With the
    # score endpoints fixed it is affine in x, which occurs only once.
    low=sum(q[0] for q in state[:-1])
    high=sum(q[1] for q in state[:-1])
    a,c=state[-1]
    lower=lambda n:(low+(n-d)*a)//n if n else a
    upper=lambda n:b.up(high+(n-d)*c,n) if n else c
    mean=min(lower(lo),lower(hi)), max(upper(lo),upper(hi))
    assert 0<=mean[0]<=mean[1]<=S
    return mean


def walk(net,view,lo,hi):
    state=(b.ZERO,)*len(view[0])
    path=[]
    h=b.ZERO
    for j,signals in enumerate(view):
        m=grouped(state,lo,hi)
        buf={}
        after=[]
        for key in zip(state,signals,strict=True):
            if key not in buf:
                buf[key]=net.cell(key[0],m,h,key[1])
            after.append(buf[key])
        h=b.ratio(b.plus(h,b.times(m,9)),10)
        state=tuple(after)
        if j%4==3:path.append(state)
    return path


def classify(path,truth):
    yes=[]
    bounds=[]
    for row,k in zip(path,truth,strict=True):
        best=(max(t[0] for i,t in enumerate(row) if k!=i),
              max(t[1] for i,t in enumerate(row) if k!=i))
        low,high=b.times(b.sub(row[k],best),12)
        assert low<=high
        if low*10**6>S:
            yes.append("1")
            bounds.append(low*SCALE//S)     # rounded down
        elif high*10**6<=S:
            yes.append("0")
            bounds.append(b.up(high*SCALE,S))  # rounded up
        else:
            yes.append("u")
            bounds.append(0)
    return "".join(yes),bounds


def witness(w,item,n):
    """Direct high precision. For finite populations use an explicit sum
    of n terms, collapsing only the local evaluation of identical rows."""
    who,first,last,one,two,_=item
    k=1+max(first+last+(who,))
    assert n is None or n>k
    def layer(tag,signal,suffix=""):
        mat=w[tag+".weight"+suffix]
        bias=w[tag+".bias"+suffix]
        return [sum((a*d for a,d in zip(row,signal,strict=True)),q)
                for row,q in zip(mat,bias,strict=True)]
    def logistic(z):return 1/(1+(-z).exp())
    def tanh(z):return 2*logistic(2*z)-1
    slots="p.learn.0.weight" in w
    r=[D(0)]*(k+1)
    h=D(0)
    output=[]
    for tick in range(12):
        avg=r[-1] if n is None else sum(r[:k]+[r[-1]]*(n-k))/n
        after=[]
        cache={}
        for i,z in enumerate(r):
            flags=[0]*6
            if tick%4==3:
                flags[5]=1
            elif tick<4:
                flags[0]=int(i==who)
                flags[2]=1
            else:
                edge,real=(first,one) if tick<8 else (last,two)
                flags[1]=int(i in edge)
                flags[4-int(real)]=1
            key=(z,*flags)
            if key not in cache:
                raw=[z,avg,h,*flags]
                hidden=[tanh(v) for v in layer("p.learn.0" if slots else "p.front.0",raw)]
                if slots:
                    g,u,c=layer("p.learn.2",hidden)
                    result=z+logistic(g)*(logistic(u-2*h*logistic(c))-z)
                else:
                    a=2*z-1
                    x,y,u=layer("p.cell",hidden,"_ih")
                    p,q,v=layer("p.cell",[a],"_hh")
                    candidate=tanh(u+v*logistic(x+p))
                    result=(1+candidate+(a-candidate)*logistic(y+q))/2
                cache[key]=result
            after.append(cache[key])
        h+=D("0.9")*(avg-h)
        r=after
        if tick%4==3:output.append(r)
    return output


def contain(path,ref):
    for u,v in zip(path,ref,strict=True):
        for (lo,hi),p in zip(u,v,strict=True):
            assert D(lo)<=p*S<=D(hi)


def certify(tag,index,frame,net,w,rev):
    view,truth=plan(frame)
    work=[(6,0)]
    output=[]
    anchors=[6,96,None]
    tested=set()
    count=0
    while work:
        lo,hi=work.pop()
        bound=[]
        if count>=16000 or lo>=2**65:
            rule="uuu"
            gaps=[0]*3
        else:
            bound=walk(net,view,lo,hi)
            count+=1
            rule,gaps=classify(bound,truth)
        if bound and "u" in rule and lo!=hi:
            mid=max(lo,2*lo if hi==0 else (2*lo*hi)//(lo+hi))
            assert hi==0 or mid<hi
            q=[(lo,mid),(mid+1,hi)]
            work.extend(q if rev else q[::-1])
            continue
        for n in anchors:
            if (n is None and hi==0) or (n is not None and lo<=n and (not hi or n<=hi)):
                assert n not in tested
                contain(bound or walk(net,view,lo,hi),witness(w,frame,n))
                tested.add(n)
        output.append(dict(**tag,j=index,low=lo,high=hi,right=rule,
                           opening=gaps[0],first=gaps[1],last=gaps[2]))
    assert tested==set(anchors)
    output.sort(key=lambda x:x["low"])
    left=6
    for v in output:
        assert v["low"]==left and (v["high"]>=left or not v["high"])
        left=v["high"]+1
    assert left==1
    enc=json.dumps(output,sort_keys=True,separators=(",",":")).encode("ascii")
    return output,dict(**tag,j=index,probes=count,leaves=len(output),checks=len(tested),
                       unknown=sum("u" in v["right"] for v in output),
                       seal=hashlib.sha256(enc).hexdigest())

def run(cfg):
    guard(cfg,14400)
    frames=pair.histories(6)
    assert len(frames)==36
    regions=[]
    cases=[]
    with localcontext() as ctx:
        ctx.prec=78
        for tag,model in models(cfg):
            w=model_weights(model)
            net=b.Interval(model)
            for j in sorted(range(len(frames)),reverse=cfg.reverse):
                guard(cfg,14400)
                r,m=certify(tag,j,frames[j],net,w,cfg.reverse)
                regions.extend(r)
                cases.append(m)
            print(tag,len(regions),round(time.monotonic()-old.START,3),flush=True)
    def key(item):
        return (item["seed"],item["arm"],item["j"],item.get("low",0))
    regions.sort(key=key)
    name="tide_"+cfg.group+"_"
    for a in range(0,len(regions),5000):
        library.table(name+"part_"+str(1+a//5000),regions[a:a+5000],cfg.write)
    library.table(name+"cases",sorted(cases,key=key),cfg.write)
    guard(cfg,14400)
    print(len(cases),sum(d["unknown"] for d in cases),sum(d["probes"] for d in cases),
          round(time.monotonic()-old.START,3),flush=True)


if __name__=="__main__":
    run(parse(__doc__))
