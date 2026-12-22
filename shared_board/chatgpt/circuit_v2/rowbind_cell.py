"""ROWBIND. Examiner-derived targets available only in training. No changed forward pass."""
from pathlib import Path
import random
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rowbind_cases import REVERSAL,FLOOR,SCALE


def fields(letters,expected,seed):
    assert letters.ndim==3 and letters[:,0].shape==expected.shape
    occupied=letters[:,:,0].ne(0)
    size=occupied.sum(1)
    assert (occupied==(torch.arange(letters.shape[1])[None,:]<size[:,None])).all()
    actual=expected[:,0].ne(0)
    matches=letters.eq(expected[:,None,:]).all(2)&occupied
    assert torch.equal(matches.any(1),actual)
    g=random.Random(REVERSAL+seed)
    sham=matches.clone()
    for j,n in enumerate(size.tolist()):
        if n<2:
            assert not actual[j]
            continue
        sham[j,:n]=matches[j,:n].roll(g.randrange(1,n))
    assert torch.equal(matches.sum(1),sham.sum(1)) and not (sham&~occupied).any()
    return matches,sham


def cost(shares,active):
    mass=(shares*active).sum(1)
    use=active.any(1)
    error=-mass.clamp_min(FLOOR).log()
    return SCALE*(error*use).sum()/use.sum().clamp_min(1)
