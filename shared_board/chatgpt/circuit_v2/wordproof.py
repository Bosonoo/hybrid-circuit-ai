"""WORDPROOF. Diagnostic lexical neighbourhoods. Never part of model inference."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))

# Each row lists potential subjects, then potential traces of an appropriate use.
FIRE=(
 ("road path way tree track route","cut cutting sawed sawing slice sliced chopped chopping"),
 ("child boy girl baby kid pit","pull pulled pulling climb climbed lift lifted lower lowered tied"),
 ("boat fishermen sailors fisherman crew vessel","shine shone light lit signal signalled guide guided flash flashed"),
 ("hikers hiker walkers pair children friends","north direction directions point pointed find follow followed way path map"),
 ("boat ship vessel","nail nails nailed seal sealed patch patched hole board plank repair fixed"),
 ("tree apple apples plant orchard branches leaves","water watered watering spray sprayed soak soaked wet poured roots"),
 ("drawer letter envelope lock","unlock unlocked turn turned turning keyhole click clicked slid"),
 ("sheep flock lamb lambs","blow blew blown sounded sound called call whistle whistled"),
 ("kite string tail branches","reach reached poke poked catch caught lift lifted push pushed pull pulled"),
 ("sail boat ship family crew","mend mended sew sewed sewn stitch stitched thread repair patched"),
 ("guests people children crowd family friends","bread loaf loaves bake baked cook cooked heat hot dough"),
 ("tunnel path walls passage cave road","dark see saw shine shone beam switch switched glow glowed lit"),
)
NEW=(
 ("letters letter parcel parcels post stamps mail","weigh weighed weight weights heavy light postage stamp stamps"),
 ("dragon tail head","hold held join joined fix fixed fasten fastened attach attached"),
 ("floor museum hall tiles","gather gathered rake raked sweep swept clear cleared leaves pile piled"),
 ("pin needle","pull pulled draw drew find found lift lifted attract attracted stick stuck"),
 ("tyre tire wheel car bicycle bike","fill filled pump pumped inflate inflated air pressure"),
 ("moth insect","slide slid under slip slipped lift lifted moved move tip cup"),
 ("bank shore side village friends people","flash flashed light lit signal send sent glow shine shone"),
 ("castle tower turret sand","build built make made form formed shape shaped fill filled pile piled"),
 ("choir singers children voices group","time timing count counted seconds hand hands minute minutes tick signal sing singing"),
 ("train engine wheels toy","power connect connected fit fitted put place placed insert inserted switch switched charge"),
 ("visitors crowd children people family","picture pictures photo photograph snap snapped shoot shot click clicked flower"),
 ("dog puppy hound pup","bridge reach reached lay laid put place placed path walk walked gap"),
)
PANELS=("fire","new","alone")
ARMS=("parent","short","whole","emphasis")
METRICS=Path(__file__).with_name("metrics")
FIELDS=("cause","grounded","form","acted","same","near","use","combined","rotated","lost","early")
H=lambda b:hashlib.sha256(b).hexdigest()
stamp=lambda x:H(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def scan(lines,meta,actions,lists):
    subj,use=map(lambda s:set(s.split()),lists)
    seq=[l.split() for l in lines]
    same=near=used=both=seen=False
    count=0
    for j,k,who,has in actions:
        if who!=1 or not has:continue
        row=seq[j]
        assert meta["worker"].lower()==row[k]and meta["tool"] in row[k+2:]
        i=next(i for i in range(k+2,len(row))if row[i]==meta["tool"] and
               set(row[k+1:i]).intersection(meta["verbs"].split()))
        after=set(row[i+1:])
        for t in range(j+1,len(seq)):
            after.update(seq[t])
            if meta["effect"]not in seq[t]:continue
            count+=1
            local=bool(subj.intersection(seq[t]))
            neighbour=local or bool(subj.intersection(seq[t-1]))
            cue=bool(after.intersection(use))
            same|=local
            near|=neighbour
            used|=cue
            both|=neighbour and cue
            seen=True
    return dict(same=int(same),near=int(near),use=int(used),combined=int(both),
                seen=int(seen),matches=count)


def check_metadata(kind,meta,lines,t,i,a):
    import briar_grade as g
    actions=g.action(meta,lines)
    table=FIRE if kind=="fire"else NEW
    j=t["j"]
    facts=scan(lines,meta,actions,table[j])
    other=scan(lines,meta,actions,table[(j+1)%len(table)])
    assert t["cause"]==facts.pop("seen")==other["seen"]and t["grounded"]==t["form"]*t["cause"]
    assert t["acted"]==int(bool(actions))
    return dict(seed=i,arm=a,set=kind,j=j,swap=t["swap"],fingerprint=t["fingerprint"],
        cause=t["cause"],form=t["form"],grounded=t["grounded"],acted=t["acted"],
        matches=facts["matches"],same=facts["same"],near=facts["near"],use=facts["use"],
        combined=facts["combined"]*t["form"],rotated=int(other["near"] and facts["use"] and t["form"]),
        lost=t["grounded"]*(1-facts["combined"]),early=int(i==1 and a=="emphasis" and
             ((kind=="fire"and j==5 and t["swap"]==1)or(kind=="alone"and j==8 and t["swap"]==0))))


def samples(root,tok,i,a):
    import briar_grade as g
    p=root/f"v2briar_eval{i}"/a
    if not(p/"repeat.json").is_file():return
    x,y=[json.loads((p/(s+".json")).read_bytes())["proof"]for s in ("exam","repeat")]
    assert x==y and x["ref"]["split"]==a and x["ref"]["seed"]==i
    for kind in PANELS:
        r=x["stories"][kind]
        b=(p/(kind+"_voices.json")).read_bytes()
        assert H(b)==r["file"]
        source=json.loads(b)
        assert stamp(source)==r["contents"]and len(r["items"])==24
        for swap in (0,1):
            for j,meta in enumerate(g.questions(kind,swap)):
                row=r["items"][swap*12+j]
                assert row["j"]==j and row["swap"]==swap
                pieces=source[str(swap)]["story"][0]["ids"][j]
                if 3 in pieces:pieces=pieces[:pieces.index(3)]
                assert stamp(pieces)==row["fingerprint"]
                lines=g.score.grade.sentences(tok.decode([u-8 for u in pieces]))
                yield check_metadata(kind,meta,lines,row,i,a)


def verify(rows,prior):
    by=defaultdict(dict)
    for row in rows:
        k=tuple(row[n] for n in ("seed","arm","set"))
        j,v=row["j"],row["swap"]
        assert k[0]in (1,2,3)and k[1]in ARMS and k[2]in PANELS
        assert (j,v)not in by[k] and j in range(12)and v in (0,1)
        assert all(row[q]in (0,1) for q in FIELDS)
        old=prior[(*k,j,v)]
        assert row["fingerprint"]==old["fingerprint"]
        for n in ("cause","grounded","form","acted"):assert row[n]==int(old[n])
        assert row["same"]<=row["near"]<=row["cause"]==int(row["matches"]>0)
        assert row["use"]<=row["cause"] and row["combined"]<=min(row["use"],row["near"])
        assert row["lost"]+row["combined"]==row["grounded"] and row["rotated"]<=row["grounded"]
        assert row["early"]==int(k[0:2]==(1,"emphasis") and
              ((k[2],j,v)==("fire",5,1)or(k[2],j,v)==("alone",8,0)))
        by[k][j,v]=row
    totals=[]
    for k,panel in sorted(by.items()):
        assert len(panel)==24
        summary={q:sum(row[q]for row in panel.values())for q in FIELDS}
        paired=sum(panel[j,0]["combined"]*panel[j,1]["combined"]for j in range(12))
        inc=[u for u in panel.values() if not u["early"]]
        totals.append(dict(seed=k[0],arm=k[1],set=k[2],n=24,**summary,both_assignments=paired,
            additional=sum(row["grounded"]for row in inc),survive=sum(row["combined"]for row in inc),
            digest=stamp([panel[j,v]for v in (0,1) for j in range(12)])))
    assert len(rows)==24*len(totals) and len(totals)%3==0 and totals
    return totals


def tables(name):
    for f in sorted(METRICS.glob(name+"_???.csv")):
        with f.open(encoding="utf-8-sig",newline="")as stream:yield from csv.DictReader(stream)


def previous():
    t={}
    for v in tables("briar_items"):
        key=(int(v["seed"]),v["arm"],v["set"],int(v["j"]),int(v["swap"]))
        assert key not in t
        t[key]=v
    return t


def test():
    raw=[{k:v if k in ("arm","set","fingerprint")else int(v) for k,v in x.items()}
         for x in tables("wordproof_items")]
    data=verify(raw,previous())
    assert [{k:str(v)for k,v in x.items()}for x in data]==list(tables("wordproof_summary"))
    print("WORDPROOF",len(raw),"original scored replies",sum(x["grounded"]for x in data),
          "automatic hits",sum(x["combined"]for x in data),"with nearby context")
    print("excluding known hits",sum(x["survive"]for x in data),"of",sum(x["additional"]for x in data))


def emit(src,out):
    from tokenizers import Tokenizer
    import report
    f=src/"v2books/edition1/alphabet.json"
    assert H(f.read_bytes())=="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
    tok=Tokenizer.from_file(str(f))
    data=[x for i in (1,2,3)for a in ARMS for x in samples(out,tok,i,a)]
    stats=verify(data,previous())
    report.output("wordproof_items_001.csv",data)
    report.output("wordproof_summary_001.csv",stats)
    test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:
        assert len(sys.argv)==3
        emit(*map(Path,sys.argv[1:]))
