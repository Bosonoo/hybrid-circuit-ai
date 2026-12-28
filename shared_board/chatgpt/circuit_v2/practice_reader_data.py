"""Local reading copy of complete, repeated, unassisted REPERTORY visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repertory_scores import visit_rows,practice,stories,read,sha,pin,place,code,PUBLIC,LIMIT
from playroom_trials import play
from dresscircle_counts import BITS,FAMILY,rows,total
from counterpage_data import verified
import longkeel_grade as first
import repertory_final_grade as last


def dataset(home,i,end):
    assert home.resolve()==home and home.is_dir()
    assert i in (1,2,3) and end in (2,3,4)
    points={1:verified(first,"longkeel")}
    if end==4:points[4]=verified(last,"repertoryfinal")
    marks=total(*(list(rows(k,"dresscircle"))for k in ("packs","cases")))
    for k,g in marks.items():assert g==list(rows(k,"dresscircle"))
    for b in range(2,min(3,end)+1):
        points[b]={(v["seed"],v["arm"],v["panel"],v["j"]):v for v in marks["items"]if v["cycle"]==b}
    reports={(v["cycle"],v["arm"]):v for v in rows("runs","repertory")if v["seed"]==i}
    aa={(v["cycle"],v["arm"],v["panel"],v["j"]):v for v in rows("visits","repertory")if v["seed"]==i}
    lex=practice.Lexicon(home,i)
    world={p:play(p)for p in PUBLIC}
    data={}
    for b in range(1,end+1):
        for a in ("full","last"):
            cfg=reports[b,a]
            assert cfg["n"]==52733417 and cfg["adjust"]==(49805009 if a=="full"else 4734929)
            d=place(home,i,a,b)
            x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and pin(z)==cfg["exam"]==x["stamp"]==y["stamp"]
            assert z["code"]==code()and cfg["repeat"]==sha(d/"repeat.json")and z["limit"]==LIMIT
            assert (z["seed"],z["arm"],z["cycle"],z["model"]["model"])==(i,a,b,cfg["model"])
            visits=list(visit_rows(i,a,b,z,lex))
            assert pin(visits)==cfg["visits"]
            for v in visits:assert aa[b,a,v["panel"],v["j"]]==v
            panels={}
            for p in PUBLIC:
                group=[]
                for j,q in enumerate(world[p]):
                    batch,n=divmod(j,12)
                    trial=z["free"]["main"+str(batch)]
                    pre=stories.packet(trial["entry"],n,lex)
                    case=trial["answers"][p]
                    ans=stories.packet(case["response"],n,lex)
                    nxt=stories.packet(case["later"],n,lex)
                    v=aa[b,a,p,j]
                    assert pin(q)==v["prompt"]and v["response"]==pin(ans[1])and v["attempt"]==pin(ans[3])
                    assert stories.short(nxt,q["foil"][2])==v["follow"] and stories.silent(ans)==v["quiet"]
                    if p=="cancel":bits=""
                    else:
                        u=points[b][i,FAMILY[a]if b==1 else a,p,j]
                        bits="".join(str(u[k])for k in BITS)
                        assert int(bits=="11111" and v["eligible"])==u["complete"]
                    complete=int(v["eligible"] and bits in ("","11111"))
                    group.append(dict(entry=pre[0],reply=ans[0],later=nxt[0],review=bits,whole=complete,
                         ready=stories.silent(pre),literal=v["literal"],end=ans[2],follow=v["follow"],
                         echo=v["result"],bad=v["invalid"],quiet=v["quiet"],pieces=v["pieces"]))
                panels[p]=group
            data[a+str(b)]=dict(exam=cfg["exam"],armed=cfg["adjust"],arm=a,updates=b*640,rows=panels)
    return dict(seed=i,end=end,world=world,models=data)
