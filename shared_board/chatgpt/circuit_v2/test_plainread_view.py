"""Verify the complete offline reader against the private histories and ratings."""
from pathlib import Path
import sys,re,base64,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plainread_view import material,content,ALL,rows


def check(h,name):
    t=re.fullmatch(r"reading-(1|12|123)-([0-9a-f]{12})\.html",name)
    assert t
    starts=tuple(map(int,t[1]))
    root,g=material(h,starts)
    path=root/name
    assert path.resolve()==path
    html=path.read_bytes()
    assert hashlib.sha256(html).hexdigest()[:12]==t[2]
    assert html==content(g)
    js=html.split(b"<script>")[1].split(b"</script>")[0]
    key=base64.b64encode(hashlib.sha256(js).digest())
    assert b"'sha256-"+key+b"'" in html and b"default-src 'none'" in html
    payload=json.loads(js.split(b"const data=",1)[1].split(b";\n",1)[0])
    assert json.loads(json.dumps(g))==payload
    for token in (b"src=",b"href=",b"fetch(",b".innerHTML",b"eval(",b".write(",b"http:",b"https:"):
        assert token not in html
    danger="</script>&<script>"
    assert danger.encode() not in content({1:[danger]})
    logs=list(rows("items","plainread"))
    for i in starts:
        data=payload[str(i)]
        assert len(set((x["panel"],x["order"])for x in data))==40
        assert sum(x["panel"]=="earlier"for x in data)==4
        assert sum(x["panel"]=="plain"for x in data)==24
        assert sum(x["panel"]=="fresh"for x in data)==12
        assert all(len(x["role"])==3 and len(x["lines"])>=1 for x in data)
        assert {tuple(x["sides"])for x in data}=={tuple(ALL[1:]),tuple(reversed(ALL[1:]))}
        for arm in ALL:
            shown=[x["stories"][arm]for x in data]
            scored=[x for x in logs if x["seed"]==i and x["arm"]==arm]
            assert len(shown)==len(scored)==40
            for positive,screen in ((0,0),(1,0),(0,1),(1,1)):
                assert sum(x["semantic"]==positive and x["automatic"]==screen for x in shown)==sum(
                         x["passed"]==positive and x["screen"]==screen for x in scored)
            assert all(len(x["review"])==5 and bool(x["semantic"])==all(x["review"])for x in shown)
            print("Reading room",i,arm,len(shown),sum(x["semantic"]for x in shown),sum(x["automatic"]for x in shown))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]),sys.argv[2])
