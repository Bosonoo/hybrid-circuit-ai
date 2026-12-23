"""Local protocol tests, including reversed completion, missing and damaged parts."""
from pathlib import Path
import sys
import tempfile
import io
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_ferry as parts
import seafold_link as link


def refused(f):
    try:
        f()
    except (ValueError,PermissionError,FileNotFoundError):
        return
    raise AssertionError("fault did not stop the transfer")


def preview(p):
    f=p.with_suffix(".tar")
    sign=link.digest(f)
    import json
    parent=json.loads((p/"manifest.json").read_bytes())["weights"]
    approval=None if parent=="random" else parent
    # Only per-piece digests are retained by this local imitation.
    record={}
    left={}
    stage=0
    def call(cmd,inp,deadline,key,limit):
        assert deadline<=300
        if key.startswith("send"):
            nm=cmd.split()[-1]
            assert nm not in record and nm not in left and 'set -C' in cmd
            if nm.startswith("part00") and stage==1:
                return b'00',1
            if nm.startswith("part00") and (stage==2 or not nm.endswith("_2")):
                left[nm]=sha256(inp).hexdigest()
                raise InterruptedError("outbound imitation")
            record[nm]=len(inp),sha256(inp).hexdigest()
            if nm.startswith("part00"):assert set(left.values())=={record[nm][1]}
            return (record[nm][1]+"  "+nm+"\n").encode(),1
        if key=="join":
            seq=cmd.split("cat ")[1].split(" >")[0].split(" ")
            assert seq==sorted(record)
            start=sha256()
            with f.open("rb") as src:
                for k in seq:
                    n,mark=record[k]
                    buf=src.read(n)
                    assert sha256(buf).hexdigest()==mark
                    start.update(buf)
            return start.hexdigest().encode()+b"  payload.tar\n",1
        assert key=="unpack"
        return b"",1
    done=parts.push(f,sign,approval,call,lambda *_:None)
    assert done["sent"]==sum(n for n,_ in record.values())
    refused(lambda:parts.push(f,"0"*64,approval,call,lambda *_:None))
    if approval:
        refused(lambda:parts.push(f,sign,None,call,lambda *_:None))
    assert len(left)==2
    for stage in (1,2):
        record.clear()
        left.clear()
        try:parts.push(f,sign,approval,call,lambda *_:None)
        except ValueError:assert stage==1 and not left
        except InterruptedError:assert stage==2 and len(left)==3
        else:raise AssertionError("transport accepted a faulty part")
    print("outbound rehearsal",done["parts"],done["sent"])


def receive():
    script=(Path(__file__).parent/"seafold_link.py").read_bytes()
    identity=sha256(script).hexdigest()
    with tempfile.TemporaryDirectory() as home:
        q=Path(home).resolve()
        for kind,arm in [("timing","aligned"),("course","frozen"),("course","shuffled")]:
            p=q/(kind+"_"+arm)
            p.mkdir()
            for name in link.expected(kind,arm):
                (p/name).write_bytes(b"z"*link.WEIGHTS if name.endswith("f32") else b'{"score":1234}')
            buf=io.BytesIO()
            link.transmit(q,kind,arm,buf)
            gold=buf.getvalue()
            def execute(cmd,inp,deadline,key,limit):
                if key.startswith("pack"):
                    assert inp==script and "set -C" in cmd
                    n=("returned_"+kind+"_"+arm).encode()
                    return str(len(gold)).encode()+b"\n"+sha256(gold).hexdigest().encode()+b"  "+n+b"\n",0
                assert cmd.startswith("dd if=returned_")
                stride=int(cmd.split("bs=")[1].split()[0])
                start=stride*int(cmd.split("skip=")[1].split()[0])
                block=gold[start:start+stride]
                assert len(block)==limit
                if start==0 and fault==3:
                    if not key.endswith("_2"):raise InterruptedError("offline interruption")
                if start==0 and fault==4:raise TimeoutError("offline interruption")
                if fault in (1,2) and start==0:
                    block=b"Q"+block[1:] if fault==1 else block[:-1]
                return block,0
            def go():
                return parts.pull(kind,arm,identity,script,execute,lambda *_:None)
            for fault in (1,2):
                refused(go)
            fault=4
            try:go()
            except TimeoutError:pass
            else:raise AssertionError("unbounded recovery")
            fault=3
            assert go()[0]==gold
            fault=0
            body,_=go()
            assert body==gold
            sub=q/("local_"+kind+"_"+arm)
            sub.mkdir()
            digests=link.receive(sub,kind,arm,body)
            assert all(y==link.digest(p/nm)for nm,y in digests.items())
    print("segmented retrieval checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    receive()
    if len(sys.argv)>1:
        preview(Path(sys.argv[1]).resolve())
