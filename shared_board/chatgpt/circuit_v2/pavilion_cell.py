"""PAVILION. The changed read and write are a single operation on this writer's contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placardr_cell import prior,mix,torch
from sparekey_cell import key,deposit
from sparekey_live import Talk as Original


def edge(floor,layer,reader,bank,seen,past):
    original,telemetry=prior(floor,layer,reader,bank,seen,past,"conflict")
    saved,_,_,echo,d,posted=telemetry
    _,(base,mode),details,post,prime,marks,gain,aux=original
    read,held,signal=aux[5:]
    strength=details[0].sum(-1).clamp(0.,1.)
    a=key(seen)
    similar=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
    pressure=(similar*strength[:,None,:]).amax(2)
    weight=1.-(1.-held)*pressure
    kept=deposit(saved,seen,posted*weight[:,:,None])
    output=mix(base,read,d,signal,echo,"knee")
    return kept,(output,mode),details,post,prime,marks,gain,aux


class Talk(Original):
    def signals(self,net,layer,bank,features,past):
        return edge(net.floor,layer,net.switchplate,bank,features,past)
