"""Negative and round-trip checks without network access or weights."""
from pathlib import Path
import io
import sys
import tempfile
import struct
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_link as a


def rejects(f,*args):
    try:
        f(*args)
    except (ValueError,FileExistsError,struct.error):
        return
    raise AssertionError("accepted a malformed attempt")


def main():
    assert not sys.flags.optimize
    assert abs(a.upper(.32,.04,.01,.02,1)-.625)<1e-9
    rejects(a.upper,1,1,float("nan"),0,1)
    rejects(a.expected,"course","../")
    rejects(a.parse,b'{"x":2,"x":3}')
    rejects(a.parse,b'{"x":1e700}')
    rejects(a.parse,b'{"x":NaN}')
    assert len(a.expected("course","shuffled"))==23
    assert len(a.expected("timing","aligned"))==6
    with tempfile.TemporaryDirectory() as root:
        p=Path(root).resolve()
        origin=p/"inputs"
        stage=origin/"course_frozen"
        stage.mkdir(parents=True)
        for k in a.expected("course","frozen"):
            (stage/k).write_bytes(b'{"test":3}')
        o=io.BytesIO()
        a.transmit(origin,"course","frozen",o)
        b=o.getvalue()
        for bad in (b"",b[1:],b[:-1],b+b"x",b[:-1]+b"!",b[:len(a.MAGIC)]+b"\xff"*4,b[:-90]):
            rejects(a.receive,p,"course","frozen",bad)
            assert not (p/"course_frozen").exists()
        assert len(a.receive(p,"course","frozen",b))==20
        rejects(a.receive,p,"course","frozen",b)
        assert all(a.digest(q)==a.digest(stage/q.name)for q in (p/"course_frozen").iterdir())
    if len(sys.argv)==3:
        print("outbound",a.input_check(Path(sys.argv[1]).resolve(),sys.argv[2]))
    else:
        assert sys.argv[1:] in ([],["--public"])
    print("SEAFOLD inert transfer, malformed payloads and spend arithmetic checked")


if __name__=="__main__":
    main()
