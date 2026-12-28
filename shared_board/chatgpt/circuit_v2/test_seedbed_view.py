"""SEEDBED. Confirm correspondence with each saved draft, including invisible outcomes."""
from pathlib import Path
import sys,re,json,base64,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seedbed_view as v


def test(h,name):
    starts,short=re.fullmatch(r"drafts-(1|12|123)-([0-9a-f]{12})\.html",name).groups()
    root,deck=v.material(h,tuple(map(int,starts)))
    path=root/name
    assert path==path.resolve()
    body=path.read_bytes()
    assert body==v.content(deck)and hashlib.sha256(body).hexdigest().startswith(short)
    plain=body.decode()
    script,=re.findall(r"<script>(.*?)</script>",plain,re.S)
    assert "sha256-"+base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()in plain
    assert not any(w in script for w in ("innerHTML","fetch(","eval(","localStorage","postMessage"))
    payload,=re.findall(r'atob\("([\w+/=]+)"\)',script)
    raw=json.loads(base64.b64decode(payload,validate=True))
    assert raw==json.loads(json.dumps(deck))
    for i in starts:
        data=raw[i]["turns"]
        assert set(data)==set(v.PANELS)
        for p,g in data.items():
            assert len(g)==12
            for j,r in enumerate(g):
                assert r["account"]==g[j^2]["account"]and r["object"]!=g[j^2]["object"]
                if r["aim"]:assert r["aim"]!=g[j^1]["aim"]
                assert r["drafts"]["ordinary"][0]==r["drafts"]["contrast"][0]
                assert r["drafts"]["held"]==r["drafts"]["held"][:1]*4
                for a,x in r["drafts"].items():
                    assert len(x)==4 and all((d["match"]=="11111")==bool(d["mechanism"])for d in x)
        for a,summary in raw[i]["stats"].items():
            allfour=[r["drafts"][a]for p in v.ACTIVE[1:]for r in data[p]]
            assert summary["usable"]==sum(any(d["ended"]and d["mechanism"]for d in x)for x in allfour)
            assert summary["alternatives"]==sum(len({d["mechanism"]for d in x if d["ended"]and d["mechanism"]})>1 for x in allfour)
            assert summary["ignored"]==sum(1-d["quiet"]for r in data["cancel"]for d in r["drafts"][a])
            assert summary["other"]==sum(d["exact"]for r in data["other"]for d in r["drafts"][a])
        print("SEEDBED",i,len(data)*12*16,"drafts and controls verified")
    assert "</script><img"not in v.content({"sample":"</script><img src=x>"}).decode()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]),sys.argv[2])
