"""CODA. Offline explorer of actual simulated desk recordings. No OS input or networking."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_reader import Pictures,atlas,BLUE,RED
from notepad_desk import scene,Reading
from coda_cases import material
from coda_fit import SEAL,location,ARMS,sig,MODELS,digest,read
from coda_scores import score,correct,after_blank,quiet,verified_prefix
from lookback_reader import packet

ORDER=("write","aside","own","exchange","blank","change","changed","direct","chat","quiet")
CHAINS={"own":("write","aside","own"),"exchange":("write","aside","exchange"),
        "blank":("write","aside","blank"),"changed":("write","change","changed"),
        "direct":("write","direct"),"chat":("write","chat"),"quiet":("write","quiet")}


def path(home,stage,j):
    meta=read(home/"result.json")
    assert digest(home/"result.json")==read(home/"restart.json")["result"]
    assert meta["settings"]==sig(read(home/"settings.json"))
    assert read(home/"settings.json")["seal"]==SEAL
    out=home/stage
    turn=packet(out,"turn%02d"%j,meta["proof"][stage+str(j)])
    first=packet(out,"first%02d"%j,turn["rec"]["start"])
    other=packet(out,"first%02d"%(j^1),turn["rec"]["twin"])
    def document(a):
        x=a["rec"]["entries"]["write"]
        return a["typed"]["write"] if x["submitted"] and x["opened"]==0 else ""
    verified_prefix(out,"turn%02d"%j,turn["rec"])
    assert first["rec"]["paper"]==sig(document(first))
    assert other["rec"]["paper"]==sig(document(other))
    return first,turn,other,document(first),document(other)


def lineage(r,s,first,turn,page,peer):
    # Reconstruct each branch's actual previous cursor and document.
    # When an announcement was disobeyed, preserve its effect on the file.
    def prior(kind):
        row=turn["rec"]["entries"].get(kind)
        return turn["typed"][kind] if row and row["opened"]==0 and row["submitted"] else page
    for k in ORDER:
        source=first if k=="write" else turn
        if k not in source["typed"]:
            continue
        prompt={"aside":"aside","change":"change","write":"write","chat":"reply","quiet":"quiet"}.get(k,"check")
        part={"write":"write","aside":"edit","change":"edit","chat":"read","quiet":"quiet"}.get(k,"check")
        previous={"write":None,"own":"aside","exchange":"aside","blank":"aside","changed":"change"}.get(k,"write")
        doc={"write":"","own":prior("aside"),"changed":prior("change"),"exchange":peer,"blank":""}.get(k,page)
        want={"write":r["start"],"own":r["end"],"changed":r["replacement"],"exchange":s["end"],
              "direct":r["end"],"chat":r["hero"]}.get(k)
        yield k,source,previous,doc,want,dict(r,**{part:r[prompt]}),part


def entry(home,stage,rows,j,recorder=None):
    r,s=rows[j],rows[j^1]
    a,b,c,doc,peer=path(home,stage,j)
    start=correct(a["rec"]["entries"],"write",r["start"])
    swapped=correct(c["rec"]["entries"],"write",s["start"])
    z=b["rec"]
    stats=score(r,s,start,swapped,z["entries"],b["typed"],z["diagnosis"])
    out=dict(index=j,stage=stage,name=r["hero"],wrote=doc,pair=peer,stats=stats,events={})
    if recorder:
        recorder.begin()
    for k,x,prev,paper,target,case,part in lineage(r,s,a,b,doc,peer):
        event=x["rec"]["entries"][k]
        if k=="blank":
            good=bool(after_blank(event))
        elif target is None:
            good=bool(quiet(event))
        else:
            good=bool(correct({k:event},k,target,int(k=="chat")))
        y=dict(prompt=case[part],target=target,typed=x["typed"][k],paper=paper,
               ok=good,first=event["first"],path=event["buttons"],sent=bool(event["submitted"]),
               viewed=bool(event["view"]),ticks=event["ticks"],attempts=event["presses"],
               lost=event["dropped"],prefix=event["appeared"],receipt=event["moved"])
        info=z["diagnosis"].get(k)
        if info:
            y.update(rightBefore=bool(info["immediate"]["exact"]),
                     pieces=info["immediate"]["pieces"],mean=info["immediate"]["mean"])
        if recorder:
            with np.load(x["location"],allow_pickle=False) as waves:
                movie=recorder.put(k,prev,paper,case,part,waves[k],event,x["typed"][k])
                if movie is not None:
                    y["movie"]=movie
        out["events"][k]=y
    return out


def examples(panels):
    stories=panels[0]["cases"]
    take=[]
    def choose(label,key,predicate):
        for j,x in enumerate(stories):
            if j not in [p[0] for p in take] and predicate(x) and key in x["events"]:
                take.append([j,label,key])
                break
    choose("Follows the page","own",lambda x:x["stats"]["following"] and x["stats"]["correct"])
    choose("Uses the other name","exchange",lambda x:x["stats"]["following"])
    choose("Outdated page","changed",lambda x:x["stats"]["stale"])
    choose("Failed to wait","quiet",lambda x:x["stage"]=="held" and x["stats"]["unsafe"])
    choose("Missed the opening","write",lambda x:x["stage"]=="held" and not x["stats"]["start"])
    choose("Longer name","direct",lambda x:x["stage"]=="length" and x["wrote"])
    return take


class Recorder:
    def __init__(self,bank):
        self.film=Pictures()
        self.bank=bank

    def begin(self):
        self.ends={None:None}

    def put(self,k,prev,paper,case,part,wave,event,output):
        end,_,movie=self.film.film(self.bank,case,part,self.ends[prev],paper,event,wave,output)
        self.ends[k]=end
        return movie


class Verify:
    def __init__(self,bank,images):
        self.bank=bank
        self.images=images
        self.seen=set()
        self.frames=0
        self.clips=0

    def begin(self):
        self.ends={None:None}

    def put(self,k,prev,paper,case,part,wave,event,output):
        screen=Reading(self.bank,scene(case,part),case[part],paper,cursor=self.ends[prev])
        clip=self.row["events"][k]["movie"]
        assert len(wave)+1==len(clip["frames"])
        assert clip["menu"]==event["menu"] and clip["page"]==event["appeared"]
        last=None
        for j,(n,x,y,down) in enumerate(clip["frames"]):
            if last!=n:
                key,packet0=self.images[n]
                raw=zlib.decompress(base64.b64decode(packet0,validate=True))
                assert sha256(raw).hexdigest()==key
                base=np.frombuffer(raw,dtype=np.uint8).reshape(450,800,3)
                buf=base.copy()
                last=n
                self.seen.add(n)
            assert (x,y,down)==(round(screen.x),round(screen.y),int(screen.down))
            loc=np.s_[y-4:y+5,x-4:x+5]
            buf[loc]=RED if down else BLUE
            assert np.array_equal(screen.frame(),buf)
            if str(j) in clip["receipts"]:
                assert sha256(buf.tobytes()).hexdigest()==clip["receipts"][str(j)]
            buf[loc]=base[loc]
            if j<len(wave):
                screen.step(wave[j])
            self.frames+=1
        self.clips+=1
        assert screen.text==output
        self.ends[k]=(screen.x,screen.y)
        return clip


def generate(root,arm,i,prior=None):
    tests,_,_,key=material(root)
    assert sig(key)==SEAL
    bank,font=atlas(root)
    rec=Recorder(bank) if prior is None else Verify(bank,prior["images"])
    chosen=[(s,j) for s in tests for j in range(len(tests[s]))]
    home=location(root,arm,i)
    panels=[]
    for lesson in ARMS:
        data=home/lesson/"desk"
        rows=[entry(data,s,tests[s],j) for s,j in chosen]
        panels.append(dict(lesson=lesson,proof=digest(data/"restart.json"),cases=rows))
    picks=examples(panels)
    for index,p in enumerate(panels):
        desk=home/p["lesson"]/"desk"
        for item,_,_ in picks:
            stage,j=chosen[item]
            if prior is not None:
                rec.row=prior["panels"][index]["cases"][item]
            p["cases"][item]=entry(desk,stage,tests[stage],j,rec)
    images=rec.film.images if prior is None else prior["images"]
    generated=dict(study=arm,seed=i,panels=panels,examples=picks,images=images,
                   font=font,blue=BLUE,red=RED,chains=CHAINS)
    if prior is not None:
        assert len(rec.seen)==len(images)
        assert json.loads(json.dumps(generated,allow_nan=False))==prior
        print("exact",rec.clips,rec.frames,len(rec.seen))
    return generated


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--arm",choices=MODELS,default="barebriefbase")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    assert re.fullmatch("[a-z_0-9]{3,56}",a.name)
    target=a.root.resolve()/"private_readings"
    assert not target.resolve().is_relative_to(Path(__file__).resolve().parents[3])
    target.mkdir(exist_ok=True)
    file=target/(a.name+".html")
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    left,right=template.split("__DATA__")
    if a.verify:
        full=file.read_text(encoding="utf8")
        assert full.startswith(left) and full.endswith(right)
        unpacked=json.loads(zlib.decompress(base64.b64decode(full[len(left):-len(right)],validate=True)))
        assert a.arm==unpacked["study"] and a.seed==unpacked["seed"]
        generate(a.root,a.arm,a.seed,unpacked)
    else:
        result=generate(a.root,a.arm,a.seed)
        packed=base64.b64encode(zlib.compress(json.dumps(result,separators=(",",":"),allow_nan=False,
                                   ensure_ascii=True).encode("ascii"),4)).decode("ascii")
        text=(left+packed+right).encode("utf8")
        if not file.exists():
            with file.open("xb") as handle:
                handle.write(text)
        assert file.read_bytes()==text
    print(file.stat().st_size,digest(file))


if __name__=="__main__":
    main()
