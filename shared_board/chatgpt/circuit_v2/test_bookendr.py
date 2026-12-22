from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import ROWS,DIGITS,FEATURE,Inset
from bookendr_cell import narrow,restrict,LIMIT
import bookendr_run


@torch.inference_mode()
def test():
    torch.manual_seed(31)
    original=torch.randn(3,ROWS,FEATURE)
    ids=torch.randint(8,4096,(3,ROWS,DIGITS))
    original[:,:,-1]=1.
    original[0].zero_()
    ids[0].zero_()
    original[1,3].zero_()
    ids[1,3].zero_()
    before=original.clone(),ids.clone()
    y,z=narrow(original,ids)
    assert torch.equal(y[1,:9],original[1,:9]) and not z[1,9:].count_nonzero()
    assert not y[2,8:].count_nonzero() and torch.equal(y[2,:8],original[2,:8])
    assert torch.equal(original,before[0]) and torch.equal(ids,before[1])
    from turnpage_cell import Return
    field=Return(Inset().eval())
    full=field.deposit(original,ids)
    expected=field.deposit(y,z)
    restrict(field)
    actual=field.deposit(original,ids)
    assert torch.equal(expected,actual) and torch.equal(actual[0],full[0])
    assert full[2,LIMIT:].ne(0.).any() and not actual[2,LIMIT:].ne(0.).any()
    assert all(torch.equal(a,b) for a,b in zip((y,z),narrow(y,z)))
    print("BOOKENDR verified blank, holes, full, idempotent, projected currents")


if __name__=="__main__":
    test()
