"""Offline test of the numerical lesson's optional wire compression."""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marbling_light as lesson


def check(raw):
    seal=sha256(raw).hexdigest()
    def receiving(cmd,body,timeout,name,cap):
        assert cmd==lesson.SEND and (timeout,name,cap)==(320,"data",130)
        out=subprocess.run([sys.executable,"-I","-B","-c",lesson.CODE],input=body,
                           capture_output=True,timeout=40,check=True)
        assert out.stdout==raw and not out.stderr
        return sha256(out.stdout).hexdigest().encode("ascii")+b"  extra.tar\n",0
    args=(lesson.PLAIN,raw,320,"data",130)
    send=lesson.compact(receiving,seal)
    ok=send(*args)
    assert ok[0].startswith(seal.encode("ascii"))
    for fn,values in ((send,(lesson.PLAIN,raw+b"?",320,"data",130)),
                      (send,("other",raw,320,"data",130)),
                      (send,(lesson.PLAIN,raw,320,"other",130)),
                      (lesson.compact(lambda *x:(b"bad",0),seal),args)):
        try:fn(*values)
        except ValueError:pass
        else:raise AssertionError("unverified packet")
    other=lesson.compact(lambda *x:x,seal)
    assert other("example",b"test",1,"other",3)==("example",b"test",1,"other",3)


if __name__=="__main__":
    assert not sys.flags.optimize
    check(b"synthetic"*50000)
    print("Local appendix transport validated")
