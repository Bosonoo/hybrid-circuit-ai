"""BOBBIN numerical checks on an untrained local model, no files or downloads."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bobbin_train import u,torch,wire
from test_brocade_cell import local
from bobbin_read import alternate
import bobbin_counts as g
import bobbin_report
import brocade_cases as c


def check():
    torch.set_num_threads(1)
    torch.manual_seed(8846)
    torch.use_deterministic_algorithms(True)
    x=torch.tensor([[0,1,8,32,3,2,12,11,3,1,12,3,2,3,1,22,3,2,24,3,0]])
    hot=torch.randn(1,3,640,requires_grad=True)
    z,active,k=u.emit(x,hot)
    assert torch.equal(torch.where(active[0])[0],torch.tensor([5,6,7,12,17,18]))
    assert torch.equal(z[active],hot[0][torch.tensor([0,0,0,1,2,2])])
    assert not z[~active].any()
    model=wire.Writer(wire.Longview(wire.Refrain("large",False,1),"fade",False),"open",False)
    model.requires_grad_(False).eval()
    sensor=u.m.Surface(model.embedding.weight,local,False)
    inlet=u.Drive()
    obs=sensor.lines(["Which way is it?","A word.","Will this change the earlier part?"])
    picked=torch.randn(3,15,32)
    for a in u.ARMS:
        assert not inlet(picked,obs,a).any()
    parent=model(x)
    fwd=u.voltage(model,x,z*0)
    assert torch.equal(parent[0],fwd[0])
    test,tail,_=u.voltage(model,x,z)
    assert torch.equal(parent[0][:,:5],test[:,:5])and not torch.equal(parent[0][:,5],test[:,5])
    test[:,12,:6].sum().backward()
    assert hot.grad[0,1].abs().max()>0 and hot.grad[0,2].abs().sum()==0
    assert not model.base.layers[-1]._forward_pre_hooks
    assert torch.equal(parent[0],model(x)[0])
    with torch.no_grad():
        old=None
        result=[]
        for j in range(x.size(1)):
            v,old,_=u.voltage(model,x[:,j:j+1],z[:,j:j+1],old)
            result.append(v)
        mismatch=(test-torch.cat(result,1)).abs().max()
        assert mismatch<1.e-4, mismatch
        torch.nn.init.normal_(inlet.send.weight,std=.1)
        assert not torch.equal(inlet(picked,obs,"focus"),inlet(picked,obs,"field"))
    n=0
    for i in range(1,4):
        for p in g.BOTH:
            for item in c.exam(i,p):
                assert alternate(item)!=item[1][c.TALE]
                roles=item[2]
                examples=[g.SCENES[v[0]].lessons[0][0] for v in roles]
                for j in (0,1,2,3):
                    text=" ".join(examples)if j==2 else "None."if j==3 else examples[j]
                    q=g.inspect(i,"focus",p,"normal",0,roles,(text,[],True,[],[],0),
                                (roles[1][2],[],True),[set(),set()])
                    assert(q["prompt"],q["donor"],q["ambiguous"])==(int(j==0),int(j==1),int(j==2))
                    n+=1
    print("BOBBIN parity, emit mask, no influence from future, gradients, controls",n,
          "comparisons, CPU step gap",float(mismatch))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
