"""DRYDOCK. Apply storage and retrieval changes together at every contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bulkhead_cell as write
import topmast_run as recall
from bulkhead_cell import torch,key

PRIOR=("current","only","words")
READS=("gate","bank","register","shifted","support")
MODES=PRIOR+READS


class System:
    def __init__(self,charge):
        assert charge.mode=="words"and sum(v.numel()for v in charge.parameters())==65
        self.write=write.System({"words":charge})
        self.key=key

    def step(self,floor,layer,reader,bank,seen,past,reg,mode):
        assert mode in MODES
        plain=mode if mode in PRIOR else "words"
        r,cov,meta=self.write.step(floor,layer,reader,bank,seen,past,reg,plain)
        if mode in PRIOR:return r,cov,meta
        # Both reads use the old state. No new deposit, clock advance or prompt.
        before=recall.src.cell.inherited.contact(floor,layer,bank,seen,past,"both")[1][0]
        arm="scramble"if mode=="shifted"else mode
        out,g,_=recall.treated(floor,(bank,past,reg),seen,before,r,arm)
        assert torch.equal(out[:,:5],r[1][0][:,:5])
        assert torch.equal(out[g==0],r[1][0][g==0])
        result=(r[0],(out,r[1][1]),*r[2:])
        return result,cov,meta
