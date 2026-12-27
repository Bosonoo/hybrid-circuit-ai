"""OVERTURE. In-memory numerical checks. No fitting and no files saved."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import overture_teach as aux
import overture_train as train
import overture_counts as counts
import overture_report
from overture_teach import lesson,torch,pin
from loom_counts import buckets,rows


def math_check():
    x=torch.zeros((5,9),dtype=torch.double,requires_grad=True)
    y=torch.tensor([2,1,2,3,1])
    p=[(0,1,0),(3,4,0)]
    m,n,z=aux.costs(x,y,p)
    assert z.abs().max()==0
    assert abs(m.item()-aux.math.log(9))<1.e-10 and abs(n.item()-aux.math.log(2))<1.e-10
    g=torch.autograd.grad(n,x)[0]
    assert g[0,2]<0 and g[1,2]>0 and g[2].abs().max()==0
    assert torch.equal(g[0],-g[1])and torch.equal(g[3],-g[4])
    # Affinity for the same answer on both sides must cancel from paired loss.
    with torch.no_grad():
        x[:2,2]=5.
        m1,n1,z1=aux.costs(x,y,p)
        assert n1==n and m1!=m and z1[0].tolist()==[5.,-5.]
        x[1,1]=10.
        _,n2,z2=aux.costs(x,y,p)
        assert n2<n and z2[0].tolist()==[5.,5.]


def course(home,i):
    assert train.POSITIONS[i-1]==counts.POSITION[i-1]
    lex=lesson.Lexicon(home,i)
    stamps=[]
    choices=[]
    for j in range(1,641):
        batch,values,n=lesson.training(i,j,lex,lesson.ARMS[1])
        matrix=[]
        for idx,v in enumerate(values):
            matrix.extend([idx,h,y,g,a]for h,(_,y,g,a)in enumerate(zip(*v,strict=True))if y!=-100)
        x=torch.tensor([v[0]+[0]*(n-len(v[0]))for v in values])
        row,t,y,g,req=torch.tensor(matrix).t().unbind(0)
        p=aux.indices((x,(row,t,req,y,g),None,None),j)
        for h,(start,end,prior)in enumerate(p):
            assert matrix[start][0]==2*h and matrix[end][0]==2*h+1
            for a,pos in enumerate((start,end)):
                request=batch[h*2+a][-2]
                r,t,y,g,num=matrix[pos]
                pieces=lex.pieces(request)[0]
                assert request[2]==lesson.c.TALE and pieces[prior]==y and g==0
                assert x[r,t-prior]==2 and x[r,t-prior+1:t+1].tolist()==pieces[:prior]
        stamps.append(dict(samples=[pin(batch),*map(pin,values)]))
        choices.append(pin(p))
    assert pin(choices)==train.POSITIONS[i-1]
    aux.slow.check_manifest(stamps,i,"slow")
    return choices


def dry(i,choices):
    # Score the Slow outputs twice under distinct group names. All differences
    # must be zero. Never emit these fixtures as results or use for selection.
    def old(kind):
        return [r for r in rows(kind,"foyer")if r["seed"]==i and r["arm"]=="slow"]
    if not old("fits"):return
    d={k:[]for k in ("fits","steps","writers","answers","runs","items")}
    for k,a in enumerate(aux.ARMS):
        new=[]
        for z,c in zip(old("steps"),choices,strict=True):
            new.append(dict(z,arm=a,indexes=c,choices=1+z["j"]%2,original=z["loss"],
                            wired=0,emphasis=0,contrast=0,bias=0))
        d["fits"].append(dict(old("fits")[0],arm=a,first=k,series=pin(new)))
        d["steps"].extend(new)
        if not old("writers"):continue
        for group,data in (("writers","answers"),("runs","items")):
            for v in (a,a+"_cut"):
                copy=[dict(r,arm=v)for r in old(data)]
                d[data].extend(copy)
                d[group].append(dict(old(group)[0],arm=v,items=pin(copy)))
    q=counts.total(*d.values())
    if d["writers"]:
        assert len(q["gates"])==2
        for z in q["gates"]:
            assert not any(z[k]for k in ("gain","more","min_need","cut","lost","older","intrusion","lead","passed"))
    d["steps"][13]["indexes"]="wrong"
    try:counts.total(*d.values())
    except AssertionError:return
    raise AssertionError("bad paired positions accepted")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    math_check()
    for seed in (1,2,3):
        stamps=course(Path(sys.argv[1]),seed)
        dry(seed,stamps)
        print(seed,len(stamps),pin(stamps),"paired gradients, courses and controls checked",flush=True)
