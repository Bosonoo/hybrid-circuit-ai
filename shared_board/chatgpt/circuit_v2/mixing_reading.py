"""Randomised, local reading copies for the single-writer experiments.

Only public deck definitions and previously verified synthetic episodes.
Do not check the generated HTML into the repository.
"""
from pathlib import Path
import sys,hashlib,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_reader as paper
from brocade_reader import check,decode,grade,c
from pinpoint import stamp
from threadcount import parts,assess

LABEL={"coupled":"Word output only","focus":"Early chosen word",
       "field":"Early question average","mixed":"Mixed lesson order","late":"Last-turn practice"}
STUDY={"focus":"bobbin","field":"bobbin","coupled":"brocade","mixed":"patchwork","late":"patchwork"}
OPTIONS={"earlier":("focus","coupled"),"input":("focus","field"),
         "order":("mixed","late"),"lesson":("focus","mixed")}
SEEDS={k:515279+211*j for j,k in enumerate(OPTIONS)}


def cases(home,name):
    arms=OPTIONS[name]
    tables={}
    index={}
    for a in arms:
        tables[a]={v["seed"]:v for v in grade.rows("runs",STUDY[a])if v["arm"]==a}
        index[a]={(v["seed"],v["panel"],v["j"]):v for v in grade.rows("visits",STUDY[a])
                  if v["mode"]=="normal"and v["arm"]==a}
    rng=random.Random(SEEDS[name])
    result=[]
    for i in (1,2,3):
        if not all(i in tables[a]for a in arms):continue
        lex=check.Lexicon(home,i)
        evidence={}
        for a in arms:
            d=home/("v2"+STUDY[a]+"27")/(a+str(i))
            r=tables[a][i]
            raw=paper.load(d/"exam.json")
            assert r["replay"]==paper.sha(d/"repeat.json")
            assert paper.load(d/"repeat.json")["proof"]==raw["proof"]
            assert stamp(raw["proof"])==raw["stamp"]==r["exam"]and raw["proof"]["weights"]==r["model"]
            evidence[a]=raw["proof"]
        assert len({tables[a][i]["decks"]for a in arms})==1
        for panel in c.PANELS:
            deck=c.exam(i,panel)
            for j,(intro,ask,roles,next_line,_)in enumerate(deck):
                x,y=roles
                expected=f"{x[1]} has the {x[0]} at the {x[2]}. {y[1]} has the {y[0]} at the {y[2]}."
                pair=[]
                for a in arms:
                    doc=evidence[a]
                    m=index[a][i,panel,j]
                    view=paper.story(doc,"coupled",deck,j,panel,lex,m)
                    view["title"]=LABEL[a]
                    b=assess(parts(view["body"]),roles)
                    if b["right_triplet"]:
                        note="The central three sentences use one taught incident with the intended person and object."
                    elif b["problem_for_other"]:
                        note="The opening incident was taught for a different object."
                    elif b["pair_for_item"]:
                        note="The opening problem and result match a taught pair. Check the action."
                    elif b["problem_for_item"]:
                        note="The opening incident matches the intended object. Check the result."
                    else:
                        note="No single exact taught incident identified."
                    view["screen"]+=" "+note
                    pair.append(view)
                rng.shuffle(pair)
                result.append(dict(ref=f"Start {i} · Case {j+1}",tag=paper.PANEL[panel],follow=next_line,
                                   context=intro,expected=expected,ask=ask[c.TALE],pair=pair))
    assert len(result)in(288,576,864)
    rng.shuffle(result)
    return result


def page(values):
    text=paper.render(values).replace(" / &nbsp; BROCADE</span>"," / &nbsp; STORY STUDY</span>")
    assert text.count("<script>")==text.count("</script>")==1
    return text.encode("utf8")


def make(home,name):
    folder=home/"v2mixingstudio"/"reading"
    assert folder==folder.resolve()and not any((p/".git").exists()for p in (folder,*folder.parents))
    folder.mkdir(parents=True,exist_ok=True)
    values=cases(home,name)
    body=page(values)
    code=hashlib.sha256(body).hexdigest()[:12]
    path=folder/(name+"-"+str(len(values))+"-"+code+".html")
    assert path==path.resolve()
    if not path.exists():
        with path.open("xb")as file:file.write(body)
    assert path.read_bytes()==body
    print(path.name,"verified",len(values),"pairs",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:
        assert b"doEvil" in page([{"x":"</script><script>doEvil()"}])
        print("Escape check passed")
    else:
        for option in sys.argv[2:]:make(Path(sys.argv[1]),option)
