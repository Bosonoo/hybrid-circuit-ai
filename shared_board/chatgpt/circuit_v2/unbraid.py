"""UNBRAID. Frozen sensor study. No model selection, optimisation, text injection or device."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unbraid_counts as counts
import damask_run as run
from damask_fit import torch,read,sha,digest,m,base,wire
from hemstitch_read import spelling
from unbraid_counts import u


def hints(s,entries):
    # Inspector only. No holder or address enters the natural call.
    def word(t):
        return s.word(t)[m.BODY:]
    def key(t):
        return word(t)[:m.ADDR]/m.ADDR**.5
    matrix=[]
    address=[]
    for lines,pairs,item,_,_ in entries:
        q=torch.stack([key(j)for j,k in pairs])
        v=torch.stack([word(k)for j,k in pairs])
        matrix.append((q.T@v).clamp(-1.,1.))
        address.append(key(item))
    return torch.stack(matrix),torch.stack(address)


def verify_signal(control,result):
    matrix,mode,volts,q=result
    assert control["mode"]==mode[:,:3].argmax(1).tolist()
    assert control["second"]==(mode[:,3]>=0).tolist()
    for k,v in (("address",q),("proposal",volts),("bank",matrix)):
        assert run.freeze(v)==control[k]


def branch(net,s,examples,prior=None):
    words=list(zip(*(x[0]for x in examples)))
    inputs=[s.lines(lines)for lines in words]
    blank=net.initial(len(examples))
    first=net(blank,inputs[0])
    records=[first,net(first[0],inputs[1])]
    records.append(net(records[1][0],inputs[2]))
    if prior is not None:
        for a,b in zip(prior[:3],records,strict=True):verify_signal(a,b)
    clean,item=hints(s,examples)
    def route(z):
        top=z[:,:3].topk(2,1)
        ok=(top.values[:,0]-top.values[:,1])>1.e-6
        return torch.where(ok,top.indices[:,0],-1)
    result=dict(wait=route(first[1])==1)
    for j in (1,2):
        updated,mode,tap,current=records[j]
        true=s.desired([x[j+2]for x in examples])
        def hits(x):return spelling(net,x,true)[0]
        now=route(mode)
        before=records[j-1][0]
        def address(bank,query):
            return hits(net.return_signal(bank,query,mode)[1][:,j-1])
        def proposes(spelling_ok,levels):
            return spelling_ok&(route(levels)==2)
        raw=hits(tap)
        result[("holder","place")[j-1]]=proposes(raw,mode)
        result["speech"+str(j)]=now!=1
        result["trace"+str(j)]=raw
        result["known"+str(j)]=address(before,item)
        result["one1"if j==1 else"two2"]=address(before,current)
        result["readinglevel"+str(j)]=(mode[:,3]>=0)==(j==2)
        result["choice"+str(j)]=now==2
        if j==2:
            result["fresh2"]=address(first[0],item)
            _,level,opening,_=net(first[0],inputs[j])
            result["before2"]=proposes(hits(opening),level)
        next_clean,mode_clean,answer_clean,_=net(clean,inputs[j])
        result["clean"+str(j)]=proposes(hits(answer_clean),mode_clean)
        result["cleanread"+str(j)]=hits(answer_clean)
        result["both"+str(j)]=address(clean,item)
        clean=next_clean
    assert set(result)==set(counts.KEYS)
    return [{k:int(result[k][j])for k in counts.KEYS}for j in range(len(examples))]


def forensic(s,net,study,panels,normal,reversed_):
    rows=[]
    for m in (reversed(range(32))if reversed_ else range(32)):
        # Recreate the batch shape, including both matching histories,
        # to require exact agreement with the measured GPU writer run.
        visits=panels[m]
        for b in (reversed(range(8))if reversed_ else range(8)):
            cases=[v for row in visits[6*b:6*b+6]for v in (row,row)]
            prior=normal[str(b)]["steps"]if m==31 else None
            evidence=branch(net,s,cases,prior)
            for j in range(0,12,2):
                assert evidence[j]==evidence[j+1]
                rows.append(dict(seed=study[0],arm=study[1],mask=m,j=b*6+j//2,**evidence[j]))
    return sorted(rows,key=lambda q:(q["mask"],q["j"]))


@torch.no_grad()
def experiment(home,out):
    start=time.monotonic()
    def check():
        assert shutil.disk_usage(home).free>17*2**30 and time.monotonic()-start<3600
    check()
    source={(q["seed"],q["arm"]):q for q in counts.load(counts.ROOT/"damask_runs_001.csv")}
    assert len(source)==9
    tables=dict(runs=[],items=[])
    for i in (1,2,3):
        core,s=base.setup(home,i)
        panels=u.generate(i)
        deck=u.d.q.old.digest(panels)
        assert deck==counts.PINS[i-1]
        for arm in u.d.ARMS:
            tick=time.monotonic()
            folder=run.study.folder(out,i,arm)
            net,info=run.study.load(s,out,i,arm)
            ref=source[str(i),arm]
            first=folder/"exam.json"
            second=folder/"repeat.json"
            assert sha(first)==ref["exam"]and sha(second)==ref["repeat"]
            data=read(first)["proof"]
            assert data==read(second)["proof"]and wire.stamp(data)==ref["proof"]
            assert data["pin"]["fit"]==info and data["pin"]["code"]==run.source()
            normal=data["panels"]["novel"]
            results=forensic(s,net,(i,arm),panels,normal,False)
            assert results==forensic(s,net,(i,arm),panels,normal,True)
            assert digest(net.state_dict())==info["state"]and wire.flat(core)==wire.PARENTS[i-1]
            elapsed=round(time.monotonic()-tick,2)
            tables["items"]+=results
            tables["runs"].append(dict(seed=i,arm=arm,deck=deck,source=ref["proof"],state=info["state"],
               receipt=counts.proof(results),seconds=elapsed,code=u.d.q.old.digest(
               [sha(Path(k))for k in (__file__,counts.__file__,u.__file__)])))
            print("UNBRAID",i,arm,len(results),elapsed,flush=True)
            check()
        del core,s
    tables.update(counts.tally(tables["items"]))
    counts.save(tables)
    counts.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    experiment(*map(Path,sys.argv[1:]))
