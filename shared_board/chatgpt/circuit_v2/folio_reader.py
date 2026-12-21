"""FOLIO. Privately view direct long and short story attempts with all eight answers."""
from pathlib import Path
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import argparse
import json
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_cases import works,STRINGS,REPLIES,score
from orchard_cases import extra,PROMPTS

SOURCES={"steady":"v2longviewsteady","fade":"v2longviewfade","original":"v2orchardplain"}
SETS={"long":"Original · long","xlong":"New wording · long",
      "short":"Original · short","xshort":"New wording · short"}
VIEW={"original":"Earlier","fade":"Fading return","steady":"Sustained return"}


def digest(b):
    return sha256(b).hexdigest()


def cases(h,a,i):
    for phase,directory in SOURCES.items():
        p=h/(directory+a+str(i))
        for group in SETS:
            src=p/(group+".json")
            meta=json.loads(src.read_bytes())
            raw=(p/(group+".private")).read_bytes()
            assert digest((p/"settings.json").read_bytes())==meta["config"]
            assert digest(raw)==meta["sha256"] and meta["mode"]==group
            new=group.startswith("x")
            mode=group.removeprefix("x")
            craft,scene= (PROMPTS,extra) if new else (STRINGS,works)
            assert len(meta["rows"])==12
            for d,trial,actual in zip(scene(),json.loads(raw),meta["rows"],strict=True):
                assert d["index"]==actual["index"]
                answer=trial["draft"]["text"]
                assert digest(answer.encode())==actual["proof"]
                computed=score(d,mode,trial)
                assert all(actual[k]==v for k,v in computed.items())
                expected=[d["obj"],d["job"],"OK",d["alt"],d["name"],"OK",d["obj"],d["name"]]
                messages=[craft[0],craft[1],d["change"],craft[2],craft[3],d["sham"],craft[2],craft[3]]
                qa=[(m,trial[k]["text"],r,actual["get_"+k],trial[k]["reason"])
                       for k,m,r in zip(REPLIES,messages,expected,strict=True)]
                key=f"{phase}-{group}-{d['index']}"
                yield dict(phase=phase,task=group,case=key,mode=mode,j=d["index"],raw=answer,info=d,
                      title=d[mode],qa=qa,record=actual,sha=digest(src.read_bytes()))


def textdetail(reply):
    msg,said,goal,ok,ending=reply
    which="right" if ok else "wrong"
    feedback="Correct" if ok else "Expected "+goal
    if ending!="end":
        feedback+=" · reached cap"
    return ('<li><div>'+escape(msg)+'</div><div><code>'+escape(said or "∅")+
          '</code><small class="'+which+'">'+escape(feedback)+'</small></div></li>')


def article(s,available):
    d,r=s["info"],s["record"]
    key=s["case"]
    take=s["mode"]=="long"
    anchors=[]
    for phase,label in VIEW.items():
        tag=phase+"-"+s["task"]+"-"+str(s["j"])
        if tag in available:
            anchors.append('<a href="#'+tag+'">'+label+'</a>')
    twin=s["phase"]+"-"+s["task"]+"-"+str(s["j"]^1)
    if twin in available:
        anchors.append('<a href="#'+twin+'">Other object</a>')
    bits=[("Name",d["name"],r["person"]),("Object",d["obj"],r["item"]),
          ("Occupation",d["job"],r["job"]),("Related term",None,r["use"])]
    tags="".join('<span>'+t+' · '+escape(x or ("present" if flag else "missing"))+
          (" × "+str(flag) if x and t!="Occupation" else "")+'</span>' for t,x,flag in bits)
    labels="".join('<a href="#'+p+'-'+s["task"]+"-"+str(s["j"])+'-qa">Answers</a>'
                   for p in [s["phase"]])
    t='<article id="'+key+'"><div class="caption">'+VIEW[s["phase"]]+' &nbsp; / &nbsp; '+SETS[s["task"]]
    t+=' &nbsp; / &nbsp; '+str(s["j"]+1).zfill(2)+'</div>'
    t+='<h2>'+escape(s["title"])+'</h2>'
    t+='<div class="metrics"><b>'+format(r["nwords"],",")+' words</b> · '
    t+=("Ended on its own" if r["stopped"] else "Reached the limit")+' · '
    t+=str(sum(v[3] for v in s["qa"]))+' of 8 answers · '
    t+=("Passed the automated text checks" if r["through"] else "Incomplete")+'</div>'
    t+='<div class="pills">'+tags+'</div>'
    t+='<p class="nav">'+labels+"".join(anchors)+'<a href="#catalog">All drafts</a></p>'
    t+='<div class="story">'+escape(s["raw"])+'</div>'
    t+='<section id="'+key+'-qa"><h3>After the draft</h3>'
    t+='<p>Two questions, then two different futures from the same saved state. Each answer below is exactly what the writer produced. An empty answer appears as ∅.</p>'
    for title,part in (("First questions",s["qa"][:2]),("Genuine correction",s["qa"][2:5]),
                       ("Hypothetical change",s["qa"][5:])):
        t+='<h4>'+title+'</h4><ol>'+"".join(textdetail(u) for u in part)+'</ol>'
    t+='<details><summary>How this attempt was marked</summary><p>'
    if take:
        t+='A long draft needs at least 1,200 words, the name and object both before and after the first 900 words, and at least 90% distinct four-word sequences. '
    else:
        t+='A short draft needs 15 to 180 words and the requested name and object. '
    t+='Both must stop on their own, omit the competing object, include the occupation and one word in the related list, and give all eight answers. The check measures these requirements only. A draft can still wander or contradict itself.</p>'
    t+='<p>Related list · '+escape(d["use"])+'</p><p>SHA-256 of the draft</p><code>'+r["proof"]+'</code>'
    t+='<p>Measurement receipt</p><code>'+s["sha"]+'</code></details></section>'
    t+='<p class="nav"><a href="#'+key+'">Back to opening</a><a href="#catalog">All drafts</a></p></article>'
    return t


class Validation(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids=set()
        self.links=set()
        self.drafts=[]
        self.active=False
        self.replies=0

    def handle_starttag(self,tag,attrs):
        p=dict(attrs)
        assert tag not in ("script","form","img","embed","iframe","link")
        if "id" in p:
            assert p["id"] not in self.ids
            self.ids.add(p["id"])
        if tag=="a":
            assert p["href"].startswith("#")
            self.links.add(p["href"][1:])
        if tag=="li":
            self.replies+=1
        if tag=="div" and p.get("class")=="story":
            self.active=True
            self.drafts.append("")

    def handle_data(self,data):
        if self.active:
            self.drafts[-1]+=data

    def handle_endtag(self,tag):
        if self.active and tag=="div":
            self.active=False


def run(h,a,i,name,first):
    if not re.fullmatch("[a-z0-9_]{1,48}",name):
        raise ValueError("output")
    data=list(cases(h,a,i))
    keys={s["case"] for s in data}
    assert len(keys)==len(data)==144 and first in keys
    ordered=sorted(data,key=lambda s:s["case"]!=first)
    contents=[]
    for group in SETS:
        contents.append("<h3>"+SETS[group]+"</h3>")
        for phase in SOURCES:
            body=[]
            for z in data:
                if (z["task"],z["phase"])==(group,phase):
                    n=z["info"]
                    body.append('<a href="#'+z["case"]+'">'+escape(n["name"]+" · "+n["obj"])+
                         '<small>'+format(z["record"]["nwords"],",")+' words</small></a>')
            contents.append("<h4>"+VIEW[phase]+'</h4><div class="grid">'+"".join(body)+'</div>')
    source=Path(__file__).with_name("folio_reader.html").read_text(encoding="utf8")
    assert source.count("<!--INDEX-->")==source.count("<!--PAGE-->")==1
    text=source.replace("<!--INDEX-->","".join(contents)).replace("<!--BODY-->",escape(a)+" · seed "+str(i))
    text=text.replace("<!--PAGE-->","".join(article(u,keys) for u in ordered))
    check=Validation()
    check.feed(text)
    check.close()
    assert [s["raw"] for s in ordered]==check.drafts and check.replies==1152 and check.links<=check.ids
    root=h/"private_readings"
    root.mkdir(exist_ok=True)
    file=root/(name+".html")
    doc=text.encode("utf-8")
    if not file.exists():
        with file.open("xb") as f:
            f.write(doc)
    assert file.read_bytes()==doc
    print("FOLIO",len(check.drafts),check.replies,len(check.links),len(doc),digest(doc))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=("onceballadlarge","bareequalres","barebriefbase"))
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("name")
    p.add_argument("--first",default="steady-long-5")
    run(**vars(p.parse_args()))
