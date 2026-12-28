"""BELLWIRE. Read archived order histories only, after scores are sealed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_live as base
import sparekey_live as revision
import bellwire_counts as audit
from switchplate_live_report import pin,read,sha,Lexicon,output,deck,LIMIT,contact
from ballotbox_live_report import challenge
from brocade_report import answer
from foundry_grade import judge
from ballotbox_live import IDS,BRANCH,prompt
from loom_counts import rows


def full(i,key,z,lex):
    previous=[v for v in challenge(i,"need",z,lex)if v["phase"]=="after"]
    stored=[v for v in rows("orders",key)if v["seed"]==i and v["phase"]=="after"]
    assert previous==stored
    post=z["scope"][1]
    for v in previous:
        idx=v["j"];j=IDS[idx];kind=v["target"]
        u,s,k=[v[n]for n in ("wording","test","order")]
        part=post["trials"][f"{u}{s}{k}"]
        line,y=prompt(j,u,s,k)
        assert kind==y
        get=lambda frame:answer(frame,idx,lex,LIMIT)
        response=part["output"]
        panel=("act","quiet","ask")[y]
        origin=deck()[j]
        z0=(*origin[:-1],{panel:(line,)})
        a=get(response)
        record=judge(a,get(part["later"]),[get(post["opening"])],z0,panel)
        taps=contact(lex,response["lexical"][idx],origin[6][0],record)
        yield dict(source=key,**{q:v[q]for q in audit.KEYS},
             contact=taps["tool_contact"],person=taps["holder_contact"],place=taps["site_contact"],
             internal=taps["internal"],opened=int(response["read"][idx]>0),held=int(response["hold"][idx]>0),
             current=round(response["read"][idx]*1.e6),short=int(bool(a[0].strip())and len(a[0].split())==1),
             **{q:record[q]for q in ("need","use","effect","finish","matching","words")})


def collect(h):
    table=dict(runs=[],items=[])
    for mod,key in zip((base,revision),audit.SOURCES,strict=True):
        for r in rows("runs",key):
            i=r["seed"]
            d=mod.place(h,i,"need")
            x,y=(read(d/f"{m}.json")for m in ("exam","repeat"))
            z=x["proof"]
            assert r["exam"]==x["stamp"]==y["stamp"]==pin(z)and z==y["proof"]
            assert z["code"]==mod.code()and r["repeat"]==sha(d/"repeat.json")
            assert r["model"]==z["model"]["model"]
            data=list(full(i,key,z,Lexicon(h,i)))
            table["items"].extend(data)
            table["runs"].append(dict(seed=i,source=key,exam=r["exam"],repeat=r["repeat"],
                                      model=r["model"],items=pin(data),code=sha(Path(__file__))))
    table.update(audit.total(**table))
    for k,data in table.items():
        for j in range(0,len(data),576):output(f"bellwire_{k}_{j//576+1:03d}.csv",data[j:j+576])
    audit.verify()


if __name__=="__main__":
    revision.reader.fit.setup()
    collect(Path(sys.argv[1]))
