"""Private order and blind reading of existing, synthetic return drafts."""
from pathlib import Path
from secrets import SystemRandom
from hashlib import sha256
import sys,json,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c

GROUPS=((1,0),(1,1),(5,2),(5,3),(10,0),(10,1))
VERSIONS=(("linked","writelink","linked"),("raw","braid","twice"),("mass","braidr","twice"))


def packed(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sig(x):return sha256(packed(x)).hexdigest()


def digest(p):return sha256(p.read_bytes()).hexdigest()


def read(p):return json.loads(p.read_bytes())


def source(root,seed,version,j,d,fn=read):
    name,series,mode=VERSIONS[version]
    p=Path(f"v2{series}{seed}")/mode
    a,b=[fn(root/p/(z+".json"))["proof"]for z in ("exam","replay")]
    assert a==b and a["seed"]==seed and a["arm"]==mode
    assert all(digest(Path(__file__).with_name(k+".py"))==h for k,h in a["scripts"].items())
    panel="return_"+str(d)
    file=root/p/(panel+".json")
    assert a["panels"][panel]==digest(file)
    sample=fn(file)["story"]
    seq=sample["ids"][j]
    limit=seq.index(3)if 3 in seq else len(seq)
    assert all(x==-1 for x in seq[limit+1:])
    ids=seq[:limit]
    assert all(8<=k<4096 for k in ids)
    if limit==len(seq):assert limit==192
    return ids,int(limit==len(seq)),c.signature(ids),a["panels"][panel]


def full(root):
    rows=[]
    for number,(j,d)in enumerate(GROUPS):
        group=[]
        for seed in (1,2,3):
            for version in range(3):
                ids,cut,token,panel=source(root,seed,version,j,d)
                group.append(dict(seed=seed,version=version,token=token,cut=cut,panel=panel))
        rows.append(group)
    return rows


def task(index):
    j,d=GROUPS[index]
    item=c.trial("common",j,*c.DIRECTIONS[d])
    return item["setup"]+" "+item["ask"][0]


def validate(p):
    for line in p:assert sorted(line)==list(range(9))
    assert len(p)==6


def seal(root):
    s=root/"v2leafturn"
    s.mkdir(exist_ok=True)
    p=s/"order.json"
    rows=full(root)
    if not p.exists():
        rng=SystemRandom()
        order=[rng.sample(range(9),9)for _ in GROUPS]
        data=dict(order=order,versions=sig(VERSIONS),cases=sig(GROUPS),panel=sig(rows),
            prompts=sig(list(map(task,range(len(rows))))),script=digest(Path(__file__)))
        with p.open("xb")as f:f.write(packed(data))
    v=read(p)
    validate(v["order"])
    assert v["panel"]==sig(rows)and v["cases"]==sig(GROUPS)and v["script"]==digest(Path(__file__))
    assert v["prompts"]==sig(list(map(task,range(6))))and v["versions"]==sig(VERSIONS)
    print("LEAFTURN",digest(p),len(rows)*9,flush=True)


def show(root,index):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    v=read(root/"v2leafturn/order.json")
    assert v["script"]==digest(Path(__file__))and index in range(6)
    group=v["order"][index]
    j,d=GROUPS[index]
    print("Case",index,task(index))
    shown={}
    for slot,k in enumerate(group):
        ids,cut,token,receipt=source(root,1+k//3,k%3,j,d)
        label=chr(65+slot)
        body=tok.decode([z-8 for z in ids])
        if body in shown:print(label,"= identical to",shown[body])
        else:
            print(label,json.dumps(body,ensure_ascii=False))
            shown[body]=label


def votes(root,index,grades):
    assert 0<=index<6
    source=root/"v2leafturn"
    order=digest(source/"order.json")
    scores=grades.split()
    assert len(scores)==9
    assert all(len(z)==8 and set(z[:6])<=set("012")and set(z[6:])<=set("01")for z in scores)
    p=source/f"judged{index}.json"
    out=packed(dict(order=order,case=index,scores=scores))
    if not p.exists():
        with p.open("xb")as f:f.write(out)
    assert out==p.read_bytes()
    print(index,digest(p))


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    op=sys.argv[2]
    if op=="seal":seal(h)
    elif op=="show":show(h,int(sys.argv[3]))
    elif op=="votes":votes(h,int(sys.argv[3]),sys.argv[4])
    else:raise ValueError("stage")
