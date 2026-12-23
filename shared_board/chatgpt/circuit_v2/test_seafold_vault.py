"""Validate the cold return path with a previous timing receipt, off line."""
from pathlib import Path
import io
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_vault as vault
import seafold_link as link


def rejects(f,*a):
    try:
        f(*a)
    except (ValueError,FileExistsError):
        return
    raise AssertionError("unsafe acceptance")


def verify(home):
    vault.capacity(home,16)
    src=home/"v2seafoldworker1"
    mode,arm="timing","aligned"
    stream=io.BytesIO()
    link.transmit(src,mode,arm,stream)
    raw=stream.getvalue()
    damage=raw[:101]+bytes([raw[101]^2])+raw[102:]
    for case in [raw[:-1],damage,raw+b"a",b"",bytes(link.LIMIT+1)]:
        rejects(vault.decode,case,mode,arm)
    rejects(vault.decode,raw,"course",arm)
    rejects(vault.decode,raw,mode,"frozen")
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        t=Path(tmp).resolve()
        (t/"manifest.json").write_bytes((src/"manifest.json").read_bytes())
        phases=[(mode,arm)]
        slots=vault.reserve(t,phases)
        path=vault.name(t,mode,arm)
        rejects(vault.reserve,t,phases)
        rejects(vault.inspect,path,(-1,-1))
        rejects(vault.reopen,path)
        proof=vault.seal(t,slots,src,mode,arm,raw)
        rejects(vault.seal,t,slots,src,mode,arm,raw)
        assert vault.reopen(path)==raw
        assert vault.unpack(t,t,mode,arm)==proof
        rejects(vault.unpack,t,t,mode,arm)
        for k in link.expected(mode,arm):
            a=Path("timing_aligned")/k
            assert link.digest(src/a)==link.digest(t/a)
        with path.open("r+b")as f:
            f.seek(vault.SIZE-1)
            f.write(b"!")
        rejects(vault.reopen,path)
    print("previous packet recovered exactly",len(raw),proof)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify(Path(sys.argv[1]).resolve())
