"""Verify local read-through parity without loading trained weights."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_buffer as m


def throws(fun):
    try:fun()
    except (AssertionError,ValueError):
        return
    raise AssertionError("reader did not reject invalid input")


def test():
    data=b"abcdefgh"
    h=m.sha(data)
    m.verify(data,h,8)
    throws(lambda:m.verify(data[::-1],h,8))
    throws(lambda:m.verify(data[:7],h,8))
    with tempfile.TemporaryDirectory()as t:
        root=Path(t).resolve()
        f=root/"source"/"writer.f32"
        f.parent.mkdir()
        f.write_bytes(data[::-1])
        old=root/"note"
        old.write_bytes(b"notes")
        temp=m.mirror(root,f,data)
        a=temp/"source"/"writer.f32"
        assert a.read_bytes()==data and f.read_bytes()==data[::-1]
        assert (temp/"note").read_bytes()==b"notes"
        assert (temp/"source/writer.f32").stat().st_size==8
        with a.open("rb")as stream:
            result=bytearray(8)
            assert stream.readinto(result)==8 and result==data and not stream.read(1)
        throws(lambda:a.open("wb"))
        assert f.read_bytes()==data[::-1]
        if "--light" not in sys.argv:
            import torch,seafold_wire as w
            torch.set_num_threads(1)
            torch.manual_seed(803)
            def net():return torch.nn.Sequential(torch.nn.Linear(24,70),torch.nn.Tanh(),torch.nn.Linear(70,21))
            src,uncached,cached=net(),net(),net()
            p=root/"sample.f32"
            w.dump_flat(p,src)
            blob=p.read_bytes()
            n=len(blob)//4
            check=w.flat(src)
            assert check==m.sha(blob)
            w.load_flat(p,uncached,n,check)
            m.local_wire(w,p,blob)
            w.load_flat(p,cached,n,check)
            x=torch.randn(4,24)
            assert torch.equal(uncached(x),cached(x))and torch.equal(cached(x),src(x))
            throws(lambda:w.load_flat(p,cached,n,"0"*64))
            throws(lambda:w.load_flat(p,cached,n+1,check))
    print("Local storage checks passed","minimal" if "--light"in sys.argv else "including numerical parity")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
