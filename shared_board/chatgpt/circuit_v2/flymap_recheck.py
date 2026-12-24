"""FLYMAP. Canonicalise the two retained file statistics before equality checks.

Python tuples become arrays in JSON. The research driver and all saved fit,
optimiser and weight digests stay identical. No numerical or scoring change.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flymap_run as f

original=f.wire.load


def compatible(path):
    pair,header=original(path)
    counts=header["removed"]
    assert isinstance(counts,tuple) and len(counts)==2 and all(type(v)is int for v in counts)
    fixed=dict(header,removed=list(counts))
    assert json.dumps(fixed,sort_keys=True)==json.dumps(header,sort_keys=True)
    assert fixed==json.loads(json.dumps(header))
    return pair,fixed


train_driver=f.train


def receipts(m,root,i,a,repeat,proof):
    if repeat:
        # The original four seed-one checkpoints predate the receipt fix.
        # Recover their exact native container from the hash-verified file.
        # Accept no changed values and restore list form for the JSON test.
        p=f.site(root,i)/a
        start=p/"early.pt"
        doc=json.loads((p/"fit.json").read_bytes())["proof"]
        assert f.seal(start.read_bytes())==doc["checkpoint"]
        item=f.torch.load(start,map_location="cpu",weights_only=True)["begin"]
        assert json.loads(json.dumps(item))==proof
        signature=proof["header"]
        counts=item["header"]["removed"]
        assert type(counts)in (list,tuple) and list(counts)==signature["removed"]
        proof["header"]=dict(signature,removed=counts)
        assert proof==item
    model,steps=train_driver(m,root,i,a,repeat,proof)
    if repeat:proof["header"]=signature
    return model,steps


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==5
    f.torch.set_num_threads(1)
    f.torch.set_num_interop_threads(1)
    f.torch.use_deterministic_algorithms(True)
    f.wire.load=compatible
    f.train=receipts
    f.run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
