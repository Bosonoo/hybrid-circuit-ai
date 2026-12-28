"""CROSSDRAFT. Exercise both attribution directions and all 720 practice pairs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crossdraft_teach import torch,F,branch,paired,q,OPTIONS,c
import crossdraft_train as fit
import crossdraft_counts as grade
import crossdraft_read as reader


def check(home):
    torch.set_num_threads(1)
    assert OPTIONS==grade.ARMS==fit.ARMS and grade.ALL==reader.ALL
    assert fit.TRAIN==4734929 and fit.STEPS==640
    for column in (0,1):
        real=[torch.tensor(v,requires_grad=True)for v in ([.1,2.,3.,4.],[.2,4.,6.])]
        other=[torch.tensor(v,requires_grad=True)for v in ([.3,1.,3.],[.4,6.,.5,7.])]
        loss,delta,logs=paired(real,other,1)
        assert torch.equal(delta,torch.tensor([[4.,4.5],[-3.,-6.]]))
        assert logs.tolist()==[[-2.,-6.,-9.,-13.5],[-4.,-1.,-10.,-4.]]
        assert torch.allclose(loss,F.softplus(1-delta).mean(0))
        loss[column].backward()
        for a,b in zip(real,other[::-1],strict=True):
            assert torch.equal(a.grad,-b.grad)
            assert a.grad[0]==0 and a.grad[1]>0
            if column:assert (a.grad[2:]>0).all()
            else:assert not a.grad[2:].any()
    for i in (1,2,3):
        lex=q.Lexicon(home,i)
        proofs=[]
        dose=live=0
        for j in q.SPECIAL:
            pair=q.work(i,j)[1]
            rows=[lex.package(v)for v in pair]
            plan=branch([None,None,*rows])
            starts,ys,f,guided,width=plan
            for k,(intro,req,last)in enumerate(pair):
                assert intro==pair[k^1][0]and last==pair[k^1][2]
                assert req[3]==pair[k^1][1][3]and req[0]!=pair[k^1][1][0]
                assert ys[k][f]!=ys[k^1][f]and ys[k][:f]==ys[k^1][:f]
                assert guided[k]==rows[k][0][:starts[k]]+[2]+ys[k^1][:-1]
                swap=(req[0],*pair[k^1][1][1:])
                x,y,g,l=lex.package((intro,swap))
                assert x[:-1]==guided[k]and y[starts[k]:-1]==ys[k^1]
            dose+=2*width
            live+=sum(map(len,ys))
            proofs.append(c.pin(plan))
        assert len(set(proofs))==240 and live==fit.proof(i,"entry")[-1]
        print("CROSSDRAFT",i,c.pin(proofs),dose,live,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]))
