"""STORYPORT static and local synthetic checks. No hardware order or desktop.
python -I -B test_storyport.py
python -I -B test_storyport.py INPUTS PACK1.tgz PACK2.tgz PACK3.tgz
"""
from pathlib import Path
import ast,hashlib,json,sys,tarfile,tempfile,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyport_pack as p


def refused(fn,*args):
    try:fn(*args)
    except (AssertionError,ValueError,KeyError,tarfile.TarError):return
    raise AssertionError("invalid package accepted")


def initial():
    assert sys.flags.isolated and not sys.flags.optimize
    code=p.scripts()
    assert set(code)=={"briar_deck.py","briar_core.py","storyport_run.py","storyport_scan.py"}
    assert p.field("quickstep.py","CODE")==p.field("storyport_scan.py","CODE")
    a,b=((p.HERE/name).read_bytes() for name in ("quickstep.py","storyport_scan.py"))
    assert a[a.index(b"class Serial("):]==b[b.index(b"class Serial("):]
    assert p.field("storyport_run.py","ARMS")==p.ALLOW
    assert p.field("storyport_run.py","SEND")==p.NAMES
    assert all(len(v)==3 for v in p.pins().values())
    assert len(set(p.approved.LESSONS+p.approved.ZIP+sum(p.approved.DECK,())))==15
    assert p.COUNT==52464160 and p.fade(1024)==.0003*.1 and p.fade(50)==.0003
    assert p.fade(1)<p.fade(50)>p.fade(900)>p.fade(1024)
    sample={"seed":1,"arm":"fixed","files":{name:[32,"b"*64]for name in p.NAMES},
        "trainer":p.sf.digest(p.HERE/"storyport_run.py"),"whole":"a"*64}
    sample["files"]["writer.f32"]=[4*p.COUNT,sample["whole"]]
    raw=json.dumps(sample).encode()
    assert p.header(raw,1,"fixed")==sample
    refused(p.header,raw,1,"varied")
    refused(p.header,raw,2,"fixed")
    refused(p.header,raw.replace(str(4*p.COUNT).encode(),b"99"),1,"fixed")
    refused(p.header,raw.replace(b'pilot.json',b'not_allowed.pt'),1,'fixed')
    refused(p.header,b'{"arm":"fixed",'+raw[1:],1,"fixed")
    refused(p.approved_input,b'fixture',1)
    refused(p.safeobj,b'{"x":NaN}')
    print("STORYPORT kernels and envelope ok",flush=True)


def numeric(files,arrangement,home,i):
    import numpy as np
    import storyport_run as r
    assert r.w.stamp(r.w.code())==p.approved.MODEL
    assert r.k.CHUNK==256 and r.k.N==1024
    assert all(p.fade(j)==r.k.fade(j)for j in range(1,1025))
    lesson=arrangement["lessons"]
    plans=p.pins()
    for kind in p.PARTS:
        raw={w:files.extractfile(f"{kind}_{w}.i16").read()for w in "xye"}
        data={w:np.frombuffer(v,dtype="<i2").reshape(1024,4,1024)for w,v in raw.items()}
        deck=lesson[kind]
        assert deck["receipt"]==plans[kind][i-1]
        assert p.stamp(deck)==p.approved.DECK[i-1][p.PARTS.index(kind)]
        x,y,e=r.check_arrays(deck,data)
        bad=dict(deck,x="f"*64)
        refused(r.check_arrays,bad,data)
        refused(p.check_deck,bad,i,kind)
        badx=x.copy()
        badx[0,0,0]=19
        forged=dict(deck,x=hashlib.sha256(badx).hexdigest())
        refused(r.check_arrays,forged,dict(data,x=badx))
        refused(p.check_deck,forged,i,kind)
        for arm in (r.k.ARMS if kind=="briar"else [kind]):
            mode=r.mode(arm)
            cfg=r.specification(home,i,arm,deck)
            assert cfg["horizon"]==(256 if mode=="short"else 1024)
            assert cfg["action"]==(4 if mode=="emphasis"else 1)
            assert cfg["programs"]=={k[:-3]:hashlib.sha256(v).hexdigest()for k,v in p.scripts().items()}
            for j in (0,100,1023):
                goal=r.k.weights(r.torch.from_numpy(y[j].copy()),r.torch.from_numpy(e[j].copy()),mode)
                assert r.torch.allclose(goal.sum(),r.torch.tensor(1.))
                assert max(abs(float(goal[where].sum())-a)for where,a in zip(
                        [slice(0,2),2,3],[.5,.25,.25]))<1e-6
                assert not goal[r.torch.from_numpy(y[j].copy())==-100].any()


def check_set(home,files):
    assert len(files)==3
    for i,path in enumerate(files,1):
        assert path.resolve()==path and path.is_file()
        base=p.inputs(home,i)
        data=path.read_bytes()
        lesson=p.approved_input(data,i)
        bad=data[:-1]+bytes([data[-1]^1])
        refused(p.approved_input,bad,i)
        refused(p.approved_input,data,1+i%3)
        with tarfile.open(base)as main,tarfile.open(fileobj=io.BytesIO(data))as aux:
            assert not set(main.getnames())&set(aux.getnames())
            names=set()
            with tempfile.TemporaryDirectory()as tmp:
                here=Path(tmp).resolve()
                for group in (main,aux):
                    for item in group:
                        if not item.name.endswith('.py'):continue
                        target=here/item.name
                        assert target.parent==here and item.isfile()and item.size<100000
                        raw=group.extractfile(item).read()
                        if group is main and item.name!="scriptorium_cases.py":
                            assert raw==(p.HERE/item.name).read_bytes()
                        if group is aux:assert raw==p.scripts()[item.name]
                        names.add(item.name[:-3])
                        with target.open("xb")as out:out.write(raw)
                assert len(names)==21
                # Only local approved sources. Remove the repository from
                # import paths and ensure the reduced module set is complete.
                sys.path[:]=[str(here),*[v for v in sys.path if Path(v).resolve()!=p.HERE]]
                import storyport_run as r
                assert Path(r.__file__).parent==here
                assert Path(r.k.d.__file__).read_bytes()==p.STUB
                numeric(aux,lesson,here,i)
                assert r.w.stamp(r.w.code())==p.approved.MODEL
                assert r.w.stamp(json.loads(main.extractfile("manifest.json").read())["source"])==p.approved.MODEL
                if i<3:
                    # Follow the same approved sources in the next temporary folder.
                    del sys.modules['storyport_run']
                    for name in names-{'storyport_run'}:sys.modules.pop(name,None)
                    sys.path[:]=[v for v in sys.path if Path(v).resolve()!=here]
        print("STORYPORT verified",i,p.stamp(lesson),flush=True)


if __name__=="__main__":
    initial()
    if len(sys.argv)>1:check_set(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
