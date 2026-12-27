"""Active/inactive correction, low-rank symmetry, full reversal, continuous carry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midword_cell import advance,old,nn,torch,F,ARMS,Shift
from midword_say import Talk
from playhouse_read import voice


@torch.no_grad()
def fixture():
    torch.manual_seed(553923)
    torch.set_num_threads(1)
    n=12
    code=torch.randint(0,2,(4096,32)).float()*2-1
    parent,early=[old.b.Relay(code)for _ in range(2)]
    relay=old.Advance("carry")
    relay.send.weight.normal_(std=.15)
    relay.send.bias.normal_(std=.03)
    net=nn.ModuleDict(dict(relay=parent,treadle=relay))
    start=nn.ModuleDict(dict(relay=early,treadle=relay))
    inp=[torch.randn(n,640),torch.randn(n,4096),torch.arange(8,8+n),
        F.normalize(torch.randn(n,15,32),dim=-1),torch.randn(n,4),torch.randn(n,15).softmax(1)]
    inp[2][::2]=2
    origin=old.advance(net,*inp)
    ref=old.advance(start,*inp)
    def maxdiff(a,b,q):return max(float((x[q]-y[q]).abs().max())for x,y in zip(a,b,strict=True))
    for a in ARMS:
        net["adjustment"]=Shift(early.state_dict(),parent.state_dict(),a)
        res=advance(net,*inp)
        assert maxdiff(advance(net,*inp,cut=True),origin,slice(None))==0.
        if a!="always":assert maxdiff(res,origin,slice(0,None,2))==0.
        assert maxdiff(res,origin,slice(1,None,2))>.0001
        if a=="full":
            error=maxdiff(res,ref,slice(1,None,2))
            assert error<.0001,error
        if a=="thin":thin=res
        if a=="always":
            assert maxdiff(thin,res,slice(1,None,2))==0.
            assert maxdiff(thin,res,slice(0,None,2))>.0001
    print("MIDWORD fixture",error,"full, compressed, cut and onset tests passed")
    assert issubclass(Talk,voice.Talk)


if __name__=="__main__":fixture()
