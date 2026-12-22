"""TYPEFOCUS checks. Clamping a copy cannot write into a real history."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import typefocus_exam as tc


def test():
    torch.set_num_threads(1)
    bank=torch.arange(32*192.).view(1,32,192)+1
    query=torch.ones(1,32,72)
    alternate=-query
    before=bank.clone()
    for side in (1,2):
        for mode in tc.ARMS:
            b,q=tc.controls(mode,bank,query,side,alternate)
            assert torch.equal(q,alternate if mode=="phrase" else query)
            if mode=="first":
                assert torch.equal(b[:,16*(side-1)],bank[:,16*(side-1)])
                assert int((b>0).sum())==192
            elif mode in ("side","wrong"):
                off=16*((side-1)^(mode=="wrong"))
                assert torch.equal(b[:,off:off+16],bank[:,off:off+16])
                assert int((b>0).sum())==16*192
            else:
                assert torch.equal(b,bank)
        assert torch.equal(before,bank)
    print("TYPEFOCUS opposing sides, single row and state isolation passed")


if __name__=="__main__":
    test()
