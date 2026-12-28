"""JOINERY. Independent calibration and in-place update checks for the two retention rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinery_fit import (ARMS,apply_rows,init,audit,ready,torch,source,load,digest,Current,pack,
                         m,F,B,FIRST,course,lessons,hidden,batches,update,pin)
from twinlamp_cell import Filter


def synthetic(i):
    control=Filter().requires_grad_(False).eval()
    initial=digest(control.state_dict())
    z=torch.randn(B,160)
    addr=[v.data_ptr()for v in control.parameters()]
    correction,_=init(i,"lead")
    empty=apply_rows(control,correction)
    assert initial==digest(empty.state_dict())
    with torch.no_grad():
        correction.weight.uniform_(-.02,.02)
        correction.bias.uniform_(-.02,.02)
    received=apply_rows(control,correction)
    assert initial==digest(control.state_dict())!=digest(received.state_dict())
    old=control.control(z)
    control.load_state_dict(received.state_dict())
    assert addr==[v.data_ptr()for v in control.parameters()]
    got=control.control(z)
    assert torch.equal(got[:,:2],old[:,:2])
    torch.testing.assert_close(got[:,2:],old[:,2:]+correction(z),rtol=1.e-5,atol=2.e-6)
    print("JOINERY",i,"lessons",audit(i)["comma"],"synthetic split and neutral parity",flush=True)


def saved(h,out,i):
    lex,pool,_,parent,extra,receipt=source(h,out,i)
    identity=digest(parent.state_dict())
    (ids,_),_=pack(lex,course(i,"weave"))
    features=hidden(parent,pool,ids)
    z=ids[FIRST:FIRST+B]
    x=F.embedding(z,pool)
    old=m.inspect(Current(parent,extra),x,z>=8,"split")
    draw=list(batches(i))
    for a in ARMS:
        fresh,opt=init(i,a)
        inputs,_=lessons(i,a,lex,parent,pool,ids,features)
        trained,start,final=load(h,i,a,receipt)
        for j in range(1,4):
            assert update(fresh,opt,inputs,draw[j-1],j,pool)==start["history"][j-1]
        assert fresh.weight.detach().abs().sum(1).min()>0
        assert pin(start["history"])==pin(final["history"][:110])
        new=Current(apply_rows(parent,trained),extra)
        now=m.inspect(new,x,z>=8,"split")
        assert torch.equal(old[2],now[2])and torch.equal(old[-1],now[-1])
        assert not torch.equal(old[3],now[3])
        assert digest(parent.state_dict())==identity
    print("JOINERY",i,"both learned, original unchanged, exact three first update records",flush=True)


if __name__=="__main__":
    ready()
    for seed in (1,2,3):
        synthetic(seed)
        if len(sys.argv)>1:saved(Path(sys.argv[1]),Path(sys.argv[2]),seed)
