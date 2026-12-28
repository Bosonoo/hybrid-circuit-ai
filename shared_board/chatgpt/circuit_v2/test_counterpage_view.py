"""Verify the offline reader against every original reply and all pairs before sharing."""
import base64,hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpage_view import page
from counterpage_data import PANELS,rows,play


def check(h,name):
    token=re.fullmatch(r"tools-(1|12|123)-[0-9a-f]{12}\.html",name)
    assert token
    ids=tuple(map(int,token[1]))
    path,html=page(h,ids)
    assert path.name==name and path.read_bytes()==html and path==path.resolve()
    body=html.decode()
    script,=re.findall(r"<script>(.*?)</script>",body,re.S)
    digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'"in body and "default-src 'none'"in body
    data,=re.findall(r'atob\("([A-Za-z0-9+/=]+)"\)',script)
    assert not any(v in script for v in ("http:","https:","innerHTML","fetch(","localStorage","__DATA__"))
    result=json.loads(base64.b64decode(data,validate=True))
    assert set(result)=={"world","starts"}
    assert result["world"]==json.loads(json.dumps({p:play(p)for p in PANELS}))
    checks={(r["seed"],r["arm"],r["panel"]):r for r in rows("summary","counterpage")}
    n=0
    for i in ids:
        models=result["starts"][str(i)]
        expected=["compose","mixed","aligned"]
        for a,b in (("three","twelve"),("entry","through"),("last","full")):
            if a in models:expected.extend([a,b])
        assert list(models)==expected
        for a,z in models.items():
            for p in PANELS:
                v=z["cases"][p]
                stats=checks[i,a,p]
                assert len(v)==24 and stats["exam"]==z["digest"]
                assert sum(x["complete"]for x in v)==stats["primary"]+stats["secondary"]
                assert sum(x["reply"]==y["reply"]for x,y in zip(v[::2],v[1::2],strict=True))==stats["equal_text"]
                for x in v:
                    assert x["mark"]in ("",)if p=="cancel"else re.fullmatch(r"[01]{5}",x["mark"])
                    assert isinstance(x["reply"],str)and isinstance(x["later"],str)
                    assert "pieces"not in x and "attempt"not in x
                    n+=1
    print(name,n,"requests, openings and follow-ups, digest and grades verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]),sys.argv[2])
