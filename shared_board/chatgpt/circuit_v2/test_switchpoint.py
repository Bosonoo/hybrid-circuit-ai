"""Independent, synthetic state exchange and scorer tests. CPU only."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import switchpoint as z
import switchpoint_scores as r


def main():
    spans=z.intervals([(640,640)]*12+[(6144,1),(6176,),(128,128,1,1),(128,128,1,1)])
    x=torch.zeros(2,28197)
    y=torch.arange(1,28198).expand(2,-1).float()
    part={k:z.replace(x,y,v)for k,v in spans.items()}
    assert torch.equal(part["first"]+part["middle"]+part["late"],part["layers"])
    assert torch.equal(part["layers"]+part["writing"]+part["other"],part["all"])
    assert torch.equal(part["sham"],x)and torch.equal(part["all"],y)
    for k,v in spans.items():
        assert torch.equal(z.replace(part[k],x,v),x)
        if k!="sham":assert z.delta(x,y,v)[0][1]==2.
    class Dummy:
        def advance(self,inputs,state):
            y=torch.tensor(inputs).squeeze(-1)
            return torch.eye(5)[y],state
    out=z.likelihood(Dummy(),torch.zeros(2,5),torch.zeros(2,1),[[2,3],[1,1,3]])
    b=math.log(math.exp(1)+4)
    assert math.isclose(out[0],-math.log(5)-b)
    assert math.isclose(out[1],-math.log(5)+1-2*b)
    data={}
    for phase in z.PHASES:
        for group in z.GROUPS:
            block={}
            for j in range(48):
                q=dict(absolute=0.,relative=0.)
                for label,right in zip(z.LEADS,[True,False],strict=True):
                    signal=int(right^(group in ("writing","all")))
                    q.update({label+"_"+k:v for k,v in
                        dict(reply=signal,direct=signal,rival=1-signal,
                            gap=2*signal-1,tv=.1 if group in ("writing","all")else 0.).items()})
                block[j]=q
            data[1,"before","known",phase,group]=block
    scores=r.summary(data)
    for row in scores:
        n=48*int(row["group"]in ("writing","all"))
        assert row["true_follow"]==row["true_spoil"]==row["opposite_repair"]==n
        assert row["opposite_follow"]==row["donor_both"]==n
        assert row["signal"]==1 and row["carrier"]==int(n>0)and row["odds"]==2
    print("Synthetic interventions, unequal-length scoring, switches and donor checks passed")


if __name__=="__main__":main()
