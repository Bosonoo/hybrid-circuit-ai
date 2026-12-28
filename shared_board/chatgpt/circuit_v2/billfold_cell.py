"""BILLFOLD. Reuse the existing association currents for links seen on earlier turns."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_cell as cell
from switchplate_cell import ADDR,torch,F

MODES=("base","write","search","both")
ARMS=(*MODES,"sham","donor")


def key(seen):
    return seen[1][:,:,:ADDR]/math.sqrt(ADDR)


def deposit(bank,seen,prob):
    # All addresses share the existing connections. The update is simultaneous.
    a=key(seen)
    residual=prob@seen[1]-prob.sum(2,keepdim=True)*(a@bank)
    return (bank+a.transpose(1,2)@residual).clamp(-1.,1.)


def query(floor,bank,seen,focus):
    q=(focus[:,None]@key(seen)).squeeze(1)
    q=F.normalize(q,dim=-1,eps=.0001)
    echo=(q[:,None]@bank).squeeze(1)
    return cell.apply(floor,bank,echo)


def step(floor,layer,net,bank,seen,subject,mode="both"):
    assert mode in MODES
    saved,(usual,kind),details,post,prior,marks,amount,aux=cell.step(floor,layer,net,bank,seen,subject,"both")
    route,start,scores,sites,current,read,hold,signal=aux
    edges=scores.softmax(-1)[:,:,:-1]
    extra=deposit(saved,seen,edges)
    echo=query(floor,bank,seen,start.softmax(1))
    direct=sites.sum(1,True).clamp(0.,1.)
    path=read*(1.-direct)
    answer=usual+path[:,:,None]*(echo-signal)if mode in ("search","both")else usual
    memory=extra if mode in ("write","both")else saved
    # Keep diagnostic data off the recurrent path.
    record=(saved,edges,path,echo,direct)
    return (memory,(answer,kind),details,post,prior,marks,amount,aux),record
