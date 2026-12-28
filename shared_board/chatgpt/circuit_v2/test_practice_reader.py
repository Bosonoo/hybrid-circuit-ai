"""Rebuild the offline reader, validate every branch and check for network or active content."""
import re,hashlib,base64,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from practice_reader import page
from practice_reader_data import FAMILY,rows,play,PUBLIC


def check(home,name):
    match=re.fullmatch(r"stories-([123])-([234])-([a-f0-9]{12})\.html",name)
    assert match
    i,end=int(match[1]),int(match[2])
    path,b=page(home,i,end)
    assert path==path.resolve() and path.name==name and path.read_bytes()==b
    assert hashlib.sha256(b).hexdigest().startswith(match[3])
    body=b.decode()
    script,=re.findall(r"<script>(.*?)</script>",body,re.S)
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{key}'"in body and "default-src 'none'"in body
    assert not any(v in body for v in ("http:","https:","innerHTML","fetch(","localStorage","__DATA__"))
    data,=re.findall(r'atob\("([A-Za-z0-9+/=]+)"\)',script)
    packet=json.loads(base64.b64decode(data,validate=True))
    assert packet["seed"]==i and packet["end"]==end
    assert packet["world"]==json.loads(json.dumps({p:play(p)for p in PUBLIC}))
    sources={(r["arm"],r["cycle"]):r for r in rows("runs","repertory")if r["seed"]==i}
    history={(r["arm"],r["cycle"],r["panel"],r["j"]):r for r in rows("visits","repertory")if r["seed"]==i}
    assert len(packet["models"])==2*end
    n=0
    for a in FAMILY:
        for cycle in range(1,end+1):
            r=packet["models"][a+str(cycle)]
            assert r["exam"]==sources[a,cycle]["exam"]and r["updates"]==640*cycle and r["arm"]==a
            for p in PUBLIC:
                assert len(r["rows"][p])==24
                for j,u in enumerate(r["rows"][p]):
                    old=history[a,cycle,p,j]
                    assert u["whole"]==old["eligible"]*int(u["review"]in ("","11111"))
                    assert (p=="cancel")==(u["review"]=="")
                    assert len(u["review"])in (0,5)
                    assert u["pieces"]==old["pieces"]and bool(u["reply"])==bool(u["pieces"])
                    assert u["follow"]==old["follow"]and u["bad"]==old["invalid"]
                    assert u["quiet"]==old["quiet"]and u["end"]==old["ended"]
                    n+=1
    print(name,n,"replayed visits and script checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]),sys.argv[2])
