"""Exercise copy safety using an isolated disposable directory."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cold_copy import inspect,duplicate,verify


def prohibited(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError("accepted bad copy")


def test():
    with TemporaryDirectory()as folder:
        base=Path(folder).resolve()
        source=base/"source"
        name="v2sample/weights.f32"
        original=source/name
        original.parent.mkdir(parents=True)
        payload=bytes(range(256))*1025
        original.write_bytes(payload)
        group=[name,len(payload),sha256(payload).hexdigest()]
        def inventory(rows,j):
            p=base/("index%d.json"%j)
            p.write_bytes(json.dumps(rows).encode("ascii"))
            return p,sha256(p.read_bytes()).hexdigest()
        f,seal=inventory([group],0)
        rows=inspect(f,seal)
        prohibited(inspect,f,"0"*64)
        for j,path in enumerate(("../v2sample/weights.f32","v2x/con.pt","v2workspace01/record.pt",
                "v2here/trace.private","v2x/D:bad.json","v2sample//x.pt","v2x/../v2sample/weights.f32"),1):
            prohibited(inspect,*inventory([[path,*group[1:]]],j))
        prohibited(inspect,*inventory([group,group],10))
        target=base/"copies"
        prohibited(duplicate,source,source/"sub",rows)
        assert duplicate(source,target,rows)==verify(target,rows)==len(payload)
        prohibited(duplicate,source,target,rows)
        fresh=base/"recovered"
        assert duplicate(target,fresh,rows)==len(payload)
        assert (fresh/name).read_bytes()==payload
        (target/name).write_bytes(bytes(len(payload)))
        prohibited(verify,target,rows)
        assert original.read_bytes()==payload and (fresh/name).read_bytes()==payload
    print("cold copy and recovery checks passed")


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
