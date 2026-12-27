"""CPU test. No weights and no access to a private volume."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkpair as ink,torch
from seafold_read import answer
assert sys.flags.isolated and not sys.flags.optimize
torch.set_num_threads(1)
class Fake:
    def __init__(self):
        self.buf=torch.zeros(12,28197)
        self.x=torch.zeros((12,1),dtype=torch.long)
        self.ticks=0
        self.layout=[(640,640)]*12+[(6144,),(6144,),(128,1),(128,28197-15360-12288-129-128)]
    def advance(self,view,state=None):
        if state is None:self.buf.zero_()
        else:self.buf.copy_(state)
        self.x[:,0]=1
        out=self.one()
        self.buf.copy_(out[:,4096:])
        return out[:,:4096].clone(),self.buf.clone()
    def one(self):
        out=torch.full((12,4096),-100.)
        out[:,8]=.05
        out[:,9]=.02
        out[self.x[:,0]!=1,3]=150.
        return torch.cat((out,self.buf+self.x),1)
clock=Fake()
mask=torch.ones(4096,dtype=torch.bool)
view=dict(context=[],branches={"story":[]},after=[[],[],[]])
test=lambda rev:ink.examine_group(clock,mask,view,1,"001",rev,lambda:None)
a=test(False)
assert a==test(True)
assert a["sampled"]["story"]["ids"]!=a["original"]["story"]["ids"]
prev,state=clock.advance([])
reply,tail=ink.base.draft(clock,mask,[],state)
after=[]
for _ in range(3):
    v,tail=answer(clock,mask,[],tail)
    after.append(v)
ink.check_prior(a,dict(replies={"story":reply},after=after))
print("same original, divergent sample, reverse controls passed")
