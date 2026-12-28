"""SLUICER. Learn nothing here. Test whether existing competing writes suffice."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_cell import key,deposit
from sluice_cell import step as ordinary,torch

MODES=("local","joint","opening","rest","wide","site","reverse")


def examiner(mode,initial):
    if mode=="opening":return "joint"if initial else"local"
    if mode=="rest":return "local"if initial else"joint"
    return mode


def step(floor,layer,reader,bank,seen,subject,mode):
    assert mode in ("local","joint","wide","site","reverse")
    base="joint"if mode=="joint"else"local"
    state,log=ordinary(floor,layer,reader,bank,seen,subject,base)
    saved,_,_,_,_,posted=log
    held=state[-1][6]
    mass=state[2][0].sum(-1).clamp(0.,1.)
    peak=mass.amax(1,True)
    if mode=="site":
        a=key(seen)
        match=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
        competition=(match*mass[:,None,:]).amax(2)
    elif mode=="reverse":competition=1.-peak
    else:competition=peak
    amount=1.-(1.-held)*competition
    if mode=="local":amount=torch.ones_like(held)
    if mode=="joint":amount=held
    assert amount.min()>=0. and amount.max()<=1.
    used=posted*amount[:,:,None]
    if mode!=base:
        changed=deposit(saved,seen,used)
        state=(changed,*state[1:])
    else:assert torch.equal(deposit(saved,seen,used),state[0])
    record=dict(hold=held[:,0],primary=peak[:,0],sent=posted.sum((1,2)),kept=used.sum((1,2)))
    return state,log,record
