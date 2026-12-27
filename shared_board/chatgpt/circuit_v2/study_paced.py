"""Incrementally drain slow external writes. Storage-only variant of study_reload.

Never changes training data, parameters, optimizer settings, grade or caps.
Use for one local trial on a shared archive volume. Example
    python -I -B study_paced.py INPUTS TRIALS briar pre 1/emphasis
    python -I -B study_paced.py INPUTS TRIALS briar fit 1/emphasis
"""
from pathlib import Path
import os,time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_writes as sw
import study_reload as sr


class Drain:
    """Flush each physical chunk, then briefly let another reader or writer proceed."""
    def __init__(self,f):
        self.out=f
        self.start=time.monotonic()
        self.nbytes=0
        self.nchunk=0

    def flush(self):
        self.out.flush()

    def write(self,b):
        assert 0<len(b)<=sw.CHUNK
        size=self.out.write(b)
        if size!=len(b):raise OSError("incomplete checkpoint")
        self.out.flush()
        os.fsync(self.out.fileno())
        self.nbytes+=size
        self.nchunk+=1
        if self.nchunk%16==0:
            print("drained",self.nbytes,"bytes in",round(time.monotonic()-self.start,3),flush=True)
        time.sleep(.06)
        return size


class Sequential(sw.Sequential):
    def __init__(self,f):
        super().__init__(Drain(f))


def test():
    from tempfile import TemporaryDirectory
    from io import BytesIO
    from unittest.mock import patch
    import torch
    a=torch.arange(4751234,dtype=torch.float32)
    payload=dict(p=a,slice=a[220:],rank=torch.tensor(3),empty=a[:0])
    ref=BytesIO()
    torch.save(payload,ref)
    data=ref.getvalue()
    with TemporaryDirectory()as d:
        f=Path(d).resolve()/'step100.pt'
        with f.open('xb',buffering=0)as stream:
            r=Sequential(stream)
            with patch.object(os,'fsync',wraps=os.fsync)as sync:
                torch.save(payload,r)
                r.flush()
                assert sync.call_count==r.stream.nchunk>=3
            assert r.stream.nbytes==len(data)
        assert f.read_bytes()==data
        with sr.verified(f,sr.w.digest(f))as v:
            k=torch.load(v,map_location='cpu',weights_only=True)
            assert all(torch.equal(p,k[n])for n,p in payload.items())
            assert k['p'].untyped_storage().data_ptr()==k['slice'].untyped_storage().data_ptr()
        with f.open('ab',buffering=0)as stream:
            r=Sequential(stream)
            try:
                with patch.object(os,'fsync',side_effect=OSError('fault')):
                    r.write(bytes(sw.CHUNK))
            except OSError as x:assert str(x)=='fault'
            else:raise AssertionError('write error was suppressed')
    print("identical serialized bytes, shared state, chunk drains and sync failure checked",len(data))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==['test']:test()
    else:
        assert len(sys.argv)==6 and sr.streaming is sw
        sw.Sequential=Sequential
        print("paced",sw.CHUNK,sr.w.digest(Path(__file__)),flush=True)
        sr.run(*map(Path,sys.argv[1:3]),*sys.argv[3:])
