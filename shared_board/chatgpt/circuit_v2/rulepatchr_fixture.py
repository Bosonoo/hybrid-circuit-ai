"""Software-only orientation test. No trained model or reserved cases."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from rulepatch_fixture import Artificial
from rulepatchr_exam import examiner
import rulepatchr_cases as c
import rulepatch_exam as original


def main():
    rep = examiner()
    rep.training.engine().setup()
    assert original.grid is not rep.grid
    assert len(original.grid.fixed()) == 2 and len(rep.grid.fixed()) == 9
    model = Artificial()
    inputs = [torch.tensor([[1+i % 23, 24+((7*i+1) % 23), 47] for i in range(n)])
              for n in (300,115,114)]
    y = [arr[:,0] - 1 for arr in inputs]
    a = rep.answers(model,inputs,y,False)
    assert a == rep.answers(model,inputs,y,True)
    assert a["natural"]["practice"] == 300
    for key,mask in c.principal_masks().items():
        plain = rep.grid.unpacked(a["letters"][key], 115**2)
        for m in (mask,c.reverse_mask(mask)):
            for i in range(115):
                for j in range(115):
                    x,y0 = (i%23,j%23)
                    expected = [0]*23
                    for pos,side in ((x,"a"),(y0,"b")):
                        if m[pos]==side:
                            expected[pos] += 3
                        b = (7*pos+1) % 23
                        if m[32+b]==side:
                            expected[b] += 1
                    best = max(expected)
                    pred = expected.index(best) if expected.count(best)==1 else 23
                    got = plain[i*115+j] if m==mask else plain[j*115+i]
                    assert pred == got
    print("Artificial check", 18 * 115**2, "ordered assignments, including ties")


if __name__ == "__main__":
    main()
