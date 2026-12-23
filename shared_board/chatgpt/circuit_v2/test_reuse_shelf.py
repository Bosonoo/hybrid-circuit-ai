"""A recovery must detect corrupt data before writing and preserve intact files."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reuse_shelf as s


def refuse(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("silently accepted invalid input")


def test():
    assert not sys.flags.optimize
    with tempfile.TemporaryDirectory()as d:
        a,b=(Path(d).resolve()/v for v in ("home","shelf"))
        name="control_002"
        l,r=a/name,b/name
        l.mkdir(parents=True)
        r.mkdir(parents=True)
        (l/"words").write_bytes(b"test")
        (r/"keys").write_bytes(b"abcdef0123456789")
        (r/"locations").write_bytes(b"ABCDEFGH")
        raw=json.dumps(dict(entries=2,files={v:s.stream(p/v)for v,p in (
            ("words",l),("keys",r),("locations",r))})).encode()
        (l/"manifest.json").write_bytes(raw)
        pin=sha256(raw).hexdigest()
        def go():return s.verify(a,b,pin,True)
        assert s.verify(a,b,pin)["missing_before"]==2
        refuse(lambda:s.verify(a,b,"0"*64,True))
        with patch.object(s.shutil,"disk_usage",return_value=type("Capacity",(),dict(free=100))()):
            refuse(go)
        q=r/"locations"
        q.write_bytes(b"ABCDEFGX")
        refuse(go)
        assert not(l/"keys").exists()
        q.write_bytes(b"ABCDEFGH")
        with patch.object(s.shutil,"disk_usage",return_value=type("Capacity",(),dict(free=30*2**30))()):
            assert go()["restored"]==2
            stamp=(l/"keys").stat().st_mtime_ns
            assert go()["restored"]==0 and (l/"keys").stat().st_mtime_ns==stamp
            assert (l/"words").read_bytes()==b"test"
            (l/"keys").write_bytes(b"other")
            refuse(go)
            assert (l/"keys").read_bytes()==b"other"
    print("Numeric cache recovery checked")


if __name__=="__main__":test()
