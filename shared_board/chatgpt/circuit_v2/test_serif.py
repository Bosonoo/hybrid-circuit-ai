"""SERIF. Check whether sensitivity depends on the previous spelling sites."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from serif_cell import advance,old,nn,torch,F,ARMS,Shift
from serif_say import Talk
from playhouse_read import voice
from midword_cell import advance as thin,Shift as Base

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
    inp[-1][1]=0
    inp[-1][3]=0
    inp[-1][3,0]=1.
    inp[-1][5:]*=.25
    parent_result=old.advance(net,*inp)
    net["adjustment"]=Base(early.state_dict(),parent.state_dict(),"thin")
    active=thin(net,*inp)
    def diff(x,y,k):return max(float((a[k]-b[k]).abs().max())for a,b in zip(x,y,strict=True))
    def same(x,y,k):assert diff(x,y,k)<.0001
    for a in ARMS:
        net["adjustment"]=Shift(early.state_dict(),parent.state_dict(),a)
        current=advance(net,*inp)
        assert diff(advance(net,*inp,cut=True),parent_result,slice(None))==0.
        assert diff(current,parent_result,slice(0,None,2))==0.
        first,other=(1,3)if a=="spell"else(3,1)
        same(current,parent_result,first)
        same(current,active,other)
        assert diff(current,active,first)>.001 and diff(current,parent_result,other)>.001
        assert diff(current,active,5)>.001 and diff(current,parent_result,5)>.001
        one=net.adjustment.gate(inp[2].ne(2).float()[:,None],inp[-1])
        assert abs(one[5].item()-(.25 if a=="spell"else .75))<1.e-6
    assert issubclass(Talk,voice.Talk)
    print("SERIF parity, carry, onset and complement passed")


if __name__=="__main__":fixture()
