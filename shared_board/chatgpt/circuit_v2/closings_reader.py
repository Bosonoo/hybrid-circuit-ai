"""Build a private, unabridged reading copy from the same LONGVIEW evidence as CLOSINGS."""
from pathlib import Path
from hashlib import sha256
import sys
import argparse
import json
import re

sys.path.insert(0,str(Path(__file__).resolve().parent))
from longview_cases import assessment,scenes,QUESTIONS,REPLIES,identity,LEX,DECIDE,LIMIT,CAP,TEMP,SALT
from closings import mark,ROOT,read,MODELS,LABEL,VERSIONS,PROBES,encode,material,ANSWERS

TOKEN="/*LOCAL*/{}"


def digest(raw):
    return sha256(raw).hexdigest()


def contacts(raw,d):
    # Give the reader exact positions in the original text. JS indices are UTF-16.
    keywords=[d[k].lower() for k in ("name","obj","job","twin","alt")]
    found=[]
    words=0
    end=0
    offset=0
    def count(s):
        return len(s.encode("utf-16-le"))//2
    for m in LEX.finditer(raw):
        words+=1
        w=m[0].lower().removesuffix("'s")
        if w in keywords:
            start=offset+count(raw[end:m.start()])
            offset=start+count(m[0])
            end=m.end()
            found.append([start,offset,words,keywords.index(w)])
    return words,found


def render_one(d,record,y):
    n,where=contacts(y["draft"]["text"],d)
    assert n==record["nwords"]
    assert sum(a[3]==0 for a in where)==record["mentions"]
    assert all(int(any(a[2]>900 and a[3]==j for a in where))==record[key]
               for j,key in enumerate(("after900","object_late")))
    assert record["proof"]==digest(y["draft"]["text"].encode())
    grade=mark(record)
    q=[QUESTIONS[0],QUESTIONS[1],d["change"],QUESTIONS[2],QUESTIONS[3],
       d["sham"],QUESTIONS[2],QUESTIONS[3]]
    target=[d["obj"],d["job"],"OK",d["alt"],d["name"],"OK",d["obj"],d["name"]]
    replies=[dict(q=prompt,expected=goal,actual=y[key]["text"],end=y[key]["reason"],
                  score=record["get_"+key]) for key,prompt,goal in zip(REPLIES,q,target,strict=True)]
    return dict(index=d["index"],text=y["draft"]["text"],end=y["draft"]["reason"],
                proof=record["proof"],words=n,contacts=where,answers=replies,
                first=grade["first"],late=grade["late"],nameScreen=grade["name_screen"],
                recall=grade["recall"],allAnswers=grade["all_answers"],cross=grade["joint"],
                ready=grade["ready"],longEnd=grade["long_end"],varied=record["varied"])


def document(root,pick=None):
    assert REPLIES==ANSWERS
    assert encode(material())==(ROOT/"metrics"/"closings.csv").read_bytes().replace(b"\r\n",b"\n")
    rows=read(ROOT,"longview_named")
    registered={(r["view"],r["arm"],int(r["seed"]),r["mode"],int(r["index"])):r for r in rows}
    meta={(r["view"],r["arm"],int(r["seed"])):r for r in read(ROOT,"longview_actors")}
    groups=[]
    for g in read(ROOT,"closings"):
        v,a,i,p=g["view"],g["arm"],int(g["seed"]),g["mode"]
        if pick is not None and (v,a,i,p) not in pick:
            continue
        source=root/("v2longview"+v+a+str(i))
        settings=(source/"settings.json").read_bytes()
        cfg=json.loads(settings)
        actor=meta[v,a,i]
        assert digest(settings)==actor["proof"]
        assert cfg["phase"]==v and cfg["seed"]==i and cfg["challenge"]==identity()
        assert cfg["version"]+cfg["model"]==a+str(i)
        assert (cfg["limit"],cfg["cap"],cfg["temp"],cfg["salt"])==(LIMIT,CAP,TEMP,SALT)
        pkt=json.loads((source/(p+".json")).read_bytes())
        plain=(source/(p+".private")).read_bytes()
        assert pkt["config"]==actor["proof"] and pkt["mode"]==p
        assert pkt["sha256"]==digest(plain)==g["receipt"]
        replies=json.loads(plain)
        computed=assessment(p,replies)
        assert computed==pkt["rows"]
        samples=[]
        for j,(d,q,z) in enumerate(zip(scenes(),computed,replies,strict=True)):
            table=registered[v,a,i,p,j]
            assert {k:str(u) for k,u in q.items()}=={k:table[k] for k in table if k not in ("view","arm","seed","mode")}
            samples.append(render_one(d,q,z))
        groups.append(dict(phase=v,arm=a,seed=i,mode=p,receipt=g["receipt"],samples=samples))
    conditions={(x["phase"],x["arm"],x["seed"],x["mode"]) for x in groups}
    if pick is not None:
        assert pick==conditions
    assert groups and len(groups)==len(conditions)
    by={(g["phase"],g["arm"],g["seed"],g["mode"]):g for g in groups}
    for (v,a,i,p),x in by.items():
        if p=="sham":
            assert by[v,a,i,"untouched"]["samples"]==x["samples"]
    return dict(models=dict(zip(MODELS,LABEL)),titles={"original":"Parent","fade":"Fading","steady":"Sustained"},
                controls={"untouched":"Unaided","sham":"Copy","erase":"Erase","swap":"Exchange"},
                cases=list(scenes()),groups=groups,at=DECIDE)


def escaped(data):
    text=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    return text.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")


def destination(root,name):
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,52}",name):
        raise ValueError("unsafe output name")
    base=root.resolve(strict=True)
    out=(base/"private_readings").resolve()
    checkout=next(x for x in ROOT.parents if (x/".git").exists()) if any((x/".git").exists() for x in ROOT.parents) else ROOT
    if out.parent!=base or out.is_relative_to(checkout) or base.is_relative_to(checkout):
        raise ValueError("provide a private data root outside the checkout")
    dest=out/(name+".html")
    if dest.is_symlink():
        raise ValueError("refusing a redirected file")
    return dest


def build(root,name,verify=False):
    dest=destination(root,name)
    template=Path(__file__).with_name("closings_reader.html").read_text(encoding="utf8")
    assert template.count(TOKEN)==1
    pick=None
    if verify:
        existing=dest.read_text(encoding="utf8")
        left,right=template.split(TOKEN)
        assert existing.startswith(left) and existing.endswith(right)
        data=json.loads(existing[len(left):-len(right)])
        pick={(v["phase"],v["arm"],int(v["seed"]),v["mode"]) for v in data["groups"]}
    obj=document(root,pick)
    result=template.replace(TOKEN,escaped(obj)).encode("utf8")
    if verify or dest.exists():
        if dest.read_bytes()!=result:
            raise ValueError("preserve earlier copy and use a fresh name")
    else:
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as f:
            f.write(result)
    print(name,len(obj["groups"])*12,"drafts",len(result),"bytes",digest(result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--verify",action="store_true")
    build(**vars(cli.parse_args()))
