"""V2BATCHR. Stratify each negative without changing its frequency."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from batch_pressure import fit,cli
import surface as ui


def stratify(n,seed):
    original=ui.practice(n,seed)
    counts={}
    out=[]
    for role,k in original:
        if k in (ui.ABSENT,ui.TWINS,ui.STALE,ui.UNFOCUSED,ui.PREVIEW):
            counts.setdefault(k,seed+k)
            role=1+counts[k]%3
            counts[k]+=1
        out.append((role,k))
    return out


def practice(seed,block,j,n,device):
    idx=7410019+seed+1000*block+10*j
    return ui.make(idx,stratify(n,idx+99007),device)


if __name__=="__main__":
    fit(cli(),stage="pulse_balanced",make=practice,extra_sources=("balanced_batch",))
