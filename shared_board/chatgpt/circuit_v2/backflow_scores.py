"""BACKFLOW. Signed contributions to a measured choice after eight events."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import report
import estuary_run as m
import signpostr_train as fit
from signpost_cell import GAIN,SIZE
from test_backflow_public import summarize
from estuary_scores import file,get


def read_state(site,study,name):
    path=report.DATA/site/(name+".npz")
    assert file(path)==study["files"][name]["file"]
    with np.load(path,allow_pickle=False)as raw:
        args=[raw[k]for k in ("x","down","memory","eligibility","held","valid")]
        assert m.stamp(*args)==study["files"][name]["state"]
        assert args[2].shape==(256,4,SIZE)
        return args[2].astype("f8"),args[-1]


def ok(row,j):
    return int(row["previous"][j] and all(row["valid"][w][j] and
            row["hit"][w][j]==(row["truth"][j]^row["layout"][j]^w) for w in (0,1)))


def micro(q):return int(round(q*1e6))


@torch.inference_mode()
def collect():
    t=defaultdict(list)
    _,pairs,_,_,_,seal=m.cards()
    art,_,y=pairs[0]
    assert GAIN==14 and SIZE==32
    kernel=np.stack([np.linalg.matrix_power(m.e.A,k)[0]for k in range(33)])
    for n,c in enumerate(kernel):
        t["kernel"].append({"marks":n,**{"u"+str(d):v for d,v in enumerate(c)}})
    for i in (1,2,3):
        for kind in ("signed","gru"):
            p=m.site(Path(),i,kind)/"chain"
            if not (report.DATA/p/"replay.json").exists():continue
            res,first=get(p/"exam.json")
            replay,later=get(p/"replay.json")
            data=res["proof"]
            assert data==replay["proof"] and data["method"]=="chain"
            study=data["study"]
            assert study["deck"]==seal and data["config"]["method"]==m.method()
            source=fit.directory(Path(),kind,i)
            proof,target=get(source/"result.json")
            state=report.DATA/source/"parameters.f32"
            assert target==data["config"]["fit"]
            assert file(state)==proof["parameters"]==data["config"]["owner"]
            net=fit.build(kind,i)
            fit.assign(state,net)
            assert fit.raw_weights(net)==data["config"]["owner"]
            v=net.encode(torch.tensor(art,dtype=torch.float32)).numpy().astype("f8")
            assert v.shape==(256,2,SIZE)
            key=dict(seed=i,model=kind)
            records=study["probes"]
            errors=[]
            for mode in ("once","retain","revise"):
                correct=y^int(mode=="revise")
                begin,prior=read_state(p,study,mode+"_begin")
                end,valid=read_state(p,study,mode+"_middle")
                early=records[mode+"_0"]
                late=records[mode+"_8"]
                zero=records.get(mode+"zero")
                assert (zero is None)==(mode=="once")
                B=(GAIN/SIZE)*(v[:,0]-v[:,1])*(1.-2.*correct[:,None])
                initial=(B[:,None,:]*begin).sum(-1)
                final=(B*end[:,0]).sum(-1)
                part=initial*kernel[8]
                for row,gaps,hist in ((early,initial[:,0],prior),(late,final,valid)):
                    assert np.array_equal(row["truth"],correct)and np.array_equal(row["previous"],hist)
                    error=np.max(np.abs(gaps-np.asarray(row["margin"])))
                    assert error<1e-5,error
                    errors.append(float(error))
                # A valid start through all eight teaching boards implies
                # one accepted click and one visible outcome on each.
                for j in range(256):
                    z=dict(**key,branch=mode,j=j,eligible=int(valid[j]),
                           erase_eligible=-1 if zero is None else int(zero["previous"][j]),
                           before=micro(early["margin"][j]),after=micro(late["margin"][j]),
                           erase=-99999999 if zero is None else micro(zero["margin"][j]),
                           initial=ok(early,j),actual=ok(late,j),cleared=-1 if zero is None else ok(zero,j))
                    for k in range(4):
                        z["a"+str(k)]=micro(initial[j,k])
                        z["z"+str(k)]=micro(part[j,k])
                    z["rest"]=z["after"]-sum(z["z"+str(k)] for k in range(4))
                    t["histories"].append(z)
            t["checks"].append(dict(**key,exam=first,replay=later,origin=target,
                parameters=proof["parameters"],deck=seal,check=max(errors)))
    summarize(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for a in range(0,len(rows),1500):
            report.output("backflow_%s_%03d.csv"%(k,a//1500+1),rows[a:a+1500])
    print("BACKFLOW",len(t["checks"]),len(t["histories"]),t["decision"])


if __name__=="__main__":
    if sys.argv[1:]==["--audit"]:
        result=collect()
        for q in result["panels"]:print(q)
        for v in result["decision"]:print(v)
    else:
        assert len(sys.argv)==1
        emit()
