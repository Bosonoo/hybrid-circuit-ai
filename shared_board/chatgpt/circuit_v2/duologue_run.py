"""DUOLOGUE. Exact earlier route, quiet, mixed story and contrast exam."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_run as protocol
import duologue_fit as train
from duologue_fit import (pin,sha,place,read,save,guard,ARMS,MODES,setup,torch,x,load)
from cantilever_run import protocol as prior_tasks


def code():
    return dict(exam=sha(Path(__file__)),base=sha(Path(protocol.__file__)),
                history=pin(prior_tasks.code()),fitted=pin(train.code()))


def reader(h,i,a):
    model,doc=load(h,i,a)
    if a!="control":
        def view(_,args):return (x.mapped(args[0],"middlecov"),*args[1:])
        model.register_forward_pre_hook(view)
    return model,doc


class Observations:
    """Commit exam-only sixth-layer observations to private storage on both independent passes."""
    def __init__(self,d):
        self.directory=d/"exam_only"
        self.directory.mkdir(exist_ok=True)
        assert self.directory.resolve()==self.directory
        self.calls=[]
        self.prior=x.extract

    def __call__(self,author,p,lines):
        import os,time
        values=self.prior(author,p,lines)
        (features,valid),n,m=values
        assert valid.shape==features.shape[:2] and features.size(-1)==136
        key=pin(lines)
        dest=self.directory/(key+".pt")
        assert dest==dest.resolve()
        file=dict(key=key,values=values)
        if not dest.exists():
            temp=dest.with_suffix(f".{os.getpid()}.{time.time_ns()}.part")
            with temp.open("xb")as f:torch.save(file,f)
            assert temp.stat().st_size<12*2**20
            temp.rename(dest)
        assert 0<dest.stat().st_size<12*2**20
        record=torch.load(dest,map_location="cpu",weights_only=True)
        assert record["key"]==key
        (a,b),u,v=record["values"]
        assert (n,m)==(u,v)and torch.equal(a,features)and torch.equal(b,valid)
        self.calls.append((key,sha(dest),n,m))
        return values

    def confirm(self,cfg):
        d=self.directory
        links=sorted(self.calls)
        # Compare the multiset including repeats, independent of examiner ordering.
        record=dict(cfg=cfg,calls=[list(v)for v in links])
        path=d/"proof.json"
        if not path.exists():save(path,record)
        assert links and read(path)==record
        print("DUOLOGUE sources",len(links),len(set(links)),pin(record),flush=True)


def run(h,out,i,mode):
    d=place(h,i)
    assert mode in ("exam","repeat")
    training=read(d/"material.json")
    assert training==read(x.place(h,i)/"material.json")and training["cfg"]==x.origin(h,i)
    # Match the original packet by reusing its evaluation code in this isolated process.
    # The control is the same MiddleCov, including its source selection hook.
    recorder=Observations(d)
    with patch.object(x,"extract",recorder),patch.object(train,"load",reader),patch.multiple(protocol,train=train,place=place,
              code=code,MODES=MODES,ARMS=ARMS,guard=guard):
        protocol.run(h,out,i,mode)
    record=read(d/(mode+".json"))
    recorder.confirm(record["proof"]["cfg"])
    assert record["proof"]["cfg"]["code"]==code()and pin(record["proof"])==record["stamp"]
    print("DUOLOGUE path",i,mode,record["stamp"],round(record["seconds"],2),flush=True)


if __name__=="__main__":
    setup()
    for a in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(a),sys.argv[3])
