"""CARRYONR. Recency is a restriction on reading the echo contacts only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import carryonr_cell as c
from flydeskr_cell import begin
import test_carryon


def test():
    test_carryon.test()
    ions=c.protect.rc.alphabet()
    v=begin()
    past,n=c.deposit(v,ions,"Small blue house.")
    assert n==3
    assert torch.equal(past,c.original.deposit(v,ions,"Small blue house."))
    z=c.comparison.signature(ions,["blue"])[0]
    assert not c.inhibit(past,z,True,n)[0]
    y,n=c.deposit(past,ions,"OK.")
    same=y.clone()
    assert n==1 and torch.equal(y,c.original.deposit(past,ions,"OK."))
    assert not c.original.inhibit(y,z,True)[0]
    assert c.inhibit(y,z,True,n)[0] and torch.equal(y,same)
    assert not c.inhibit(y,z,False,n)[0]
    w=c.comparison.signature(ions,["OK"])[0]
    assert not c.inhibit(y,w,True,n)[0]
    y,n=c.deposit(y,ions,"...!?")
    assert not n and c.inhibit(y,w,True,n)[0]
    full,n=c.deposit(y,ions,"paint "*40)
    assert n==32 and c.inhibit(full,w,True,n)==c.original.inhibit(full,w,True)
    print("CARRYONR stored signals identical, current and older words separated, veto and overflow OK")


if __name__=="__main__":
    test()
