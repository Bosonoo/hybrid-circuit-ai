"""Plot the model's actual ink. No screen capture, rendering teacher or model."""
from pathlib import Path
from hashlib import sha256
import os
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
if "--labels" not in sys.argv:
    from linocut_panel import font
    from PIL import Image,ImageDraw
from linocut_lesson import SUBJECTS
from linocut_run import code
import incharacter_cases as facts

PAPER="#F9F8F4"
LINE="#D4D6D2"
DARK="#112D46"
NOTE="#526571"
GOOD="#17675E"
BAD="#9F4C24"


def proof(root):
    data=[]
    for name in ("write","rewrite","read","reread"):
        val=json.loads((root/(name+".json")).read_bytes())
        data.append(val["proof"])
    assert data[0]==data[1] and data[2]==data[3]
    assert data[0]["policy"]==data[2]["policy"]
    records=[]
    for k in range(8):
        a,b=[(root/(stem+"%02d.json"%k)).read_bytes()for stem in ("story","views")]
        for idx,r in ((0,a),(2,b)):
            assert sha256(r).hexdigest()==data[idx]["records"][str(k)]
        z,q=json.loads(a),json.loads(b)
        assert z["origin"]==q["origin"] and z["case"]==q["case"]==k
        records.append((z,q))
    return records


def draw(page,v,x,y):
    a=v["ink"]
    dots=a["image"]
    assert code(dots)==a["points"]and len(dots)==a["marks"]
    if not dots:
        word="No ink"if v["active"]else"Idle"
        page.text((x,y),word,font=font(17),anchor="mm",fill=NOTE)
        return
    u,w=zip(*dots)
    size=max(max(u)-min(u)+1,max(w)-min(w)+1)
    step=min(2.,92./size)
    dx=x-(min(u)+max(u))*.5*step
    dy=y-(min(w)+max(w))*.5*step
    for i,j in dots:
        left,top=round(dx+step*i),round(dy+step*j)
        b=int(step>=1.5)
        page.rectangle((left,top,left+b,top+b),fill=DARK)


def labels(records):
    from storymark_cases import lamp
    out=[]
    for k,(w,z)in enumerate(records):
        g=lamp.panels(lamp.SERIES[k//4])[k%4]
        item=g["original"]
        story=w["logs"][2]["sent"]if len(w["logs"])>=3 else ""
        who=facts.name(story,item["setup"]+" "+g["posts"][2][0])
        hit=int(bool(who)and facts.short(z["results"].get("return",{}).get("sent",""))==who)
        out.append((w["origin"],item["tool"],hit))
    return out


def picture(records,i,study,table):
    art=Image.new("RGB",(1310,1230),PAPER)
    page=ImageDraw.Draw(art)
    page.text((43,24),f"CIRCUIT V2.5     /     {study.upper()}     /     SEED {i}",font=font(17,True),fill=GOOD)
    page.text((41,56),"Does the pen follow the story?",font=font(42,True),fill=DARK)
    page.text((44,121),"Each row starts from the same saved story. Only its internal record of the words changes across the three drawings.",
              font=font(20),fill=NOTE)
    xs=(50,132,312,598,785,972,1175)
    for j,label in enumerate(("Case","Request","In the story","Own record","Erased","Borrowed","Name after")):
        page.text((xs[j],182),label,anchor="lm"if j<3 else"mm",font=font(19,True),fill=DARK)
    for k,(w,z)in enumerate(records):
        seal,target,hit=table[k]
        assert seal==w["origin"]
        text=w["logs"][2]["sent"]if len(w["logs"])>=3 else ""
        present=[x for x in SUBJECTS if x in facts.words(text)]
        y=267+114*k
        q=z["results"]
        page.line((42,y-57,1268,y-57),fill=LINE,width=2)
        page.text((50,y),str(k+1),font=font(19),anchor="lm",fill=NOTE)
        page.text((132,y),target.title(),font=font(20),anchor="lm",fill=DARK)
        label=" + ".join(present).title()or "None"
        if len(label)>18:label=f"{len(present)} items"
        page.text((312,y),label,font=font(20,True),anchor="lm",fill=GOOD if present==[target] else BAD)
        if not q:
            page.text((760,y),"Opening failed",font=font(20),anchor="mm",fill=BAD)
            continue
        for j,a in enumerate(("carry","erased","swap"),3):
            draw(page,q[a],xs[j],y)
        page.text((1054,y),"#"+str(z["donor"]+1),font=font(14),anchor="rm",fill=NOTE)
        answer=q.get("return",{}).get("sent","")
        verdict="Correct"if hit else"Wrong"if answer else"No reply"
        if q["carry"]["reason"]!="ink":verdict="No drawing"
        page.text((1175,y),verdict,font=font(18,True),anchor="mm",fill=GOOD if verdict=="Correct"else BAD)
    page.line((42,1124,1268,1124),fill=LINE,width=2)
    page.text((44,1140),"Recorded simulator ink, centred to fit. The number beside borrowed ink identifies the donor story. Same 12 practised shapes.",
              font=font(18),fill=NOTE)
    page.text((44,1175),"Rows 1–4 use earlier wording and 5–8 use changed wording. A matching name alone does not show that the plot was correct.",
              font=font(18),fill=NOTE)
    return art


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    study=sys.argv[1]
    i=int(sys.argv[2])
    assert study in ("storymark","storymarkr")and i in (1,2,3)
    path=Path(os.environ["CIRCUIT_V2_HOME"])/f"v2{study}{i}"/"rc"
    record=proof(path)
    if "--labels"in sys.argv:
        print(json.dumps(labels(record)))
        sys.exit(0)
    table=json.load(sys.stdin)if "--read"in sys.argv else labels(record)
    art=picture(record,i,study,table)
    p=path/"illustration.png"
    if p.exists():
        with Image.open(p)as saved:assert saved.convert("RGB").tobytes()==art.tobytes()
    else:
        with p.open("xb")as f:art.save(f,format="PNG")
    print(study,i,sha256(p.read_bytes()).hexdigest())
