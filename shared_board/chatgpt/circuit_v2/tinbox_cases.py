"""TINBOX. Paired ordinary story planning, a side question and a change of mind."""
import json,hashlib,re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

CARDS=(
 ("Mae","fox","red","blue","tower","mill","four","three","seven"),
 ("Leon","owl","green","white","cafe","park","five","one","six"),
 ("Iris","rabbit","black","yellow","school","pier","two","three","five"),
 ("Otis","parrot","white","blue","bridge","dock","six","two","eight"),
 ("Zoe","robin","grey","red","barn","station","four","five","nine"),
 ("Oscar","mouse","yellow","green","castle","market","two","two","four"),
 ("Ruth","duck","blue","red","museum","bakery","three","five","eight"),
 ("Ben","puppy","white","green","beach","hall","one","two","three"),
 ("Hugo","goat","yellow","black","garden","shop","six","one","seven"),
 ("Mina","kitten","blue","white","farm","mine","five","four","nine"),
 ("Tessa","pigeon","red","grey","theatre","store","one","three","four"),
 ("Ivan","badger","green","yellow","library","lake","four","two","six"),
)
LIMITS=(32,96,32,48,256,32,48)


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def texts(j,k,r):
    who,animal,u,v,x,y,a,b,_=CARDS[j]
    if j%4 in (1,2):x,y=y,x
    color=(u,v)[k]
    lead=f"The {u} tin goes to the {x} and the {v} tin goes to the {y}." if j%2==0 else f"The {v} tin goes to the {y} and the {u} tin goes to the {x}."
    change=("I have decided to keep the original plan. Leave the two tins where they were.",
            "I have decided to make that change. Send each tin to the other place.")[r]
    return [
       f"Can we plan a story together? {who} wants to free a little {animal}. We have a {u} tin and a {v} tin. The key is in the {color} tin. Pick a new name for the {animal}. Reply with just the name.",
       f"{lead} Where should {who} look for the key, and why?",
       f"One quick thing before we go on. What is {a} plus {b}? Just the number in words please.",
       f"I was thinking about swapping the destinations. {change} Where is the key now? Just the place, please.",
       f"Now write the ending as a short paragraph. Use the name you picked. Show where {who} goes, which tin holds the key and how the little {animal} gets free.",
       f"You named the {animal} earlier. What name did you choose? Just the name.",
       "Before I suggested swapping destinations, where did you tell me to look for the key? Just the place."]


def gold(j,k,r):
    who,animal,u,v,x,y,a,b,number=CARDS[j]
    sites=(x,y)if j%4 in (0,3)else(y,x)
    return dict(actor=who.lower(),animal=animal,tin=(u,v)[k],other=(v,u)[k],number=number,
                first=sites[k],last=sites[k^r],rival=sites[(1-k)^r])


def audit():
    deck={}
    assert len(CARDS)==len({q[0] for q in CARDS})==12
    for j in range(12):
        for k in (0,1):
            for r in (0,1):
                z=texts(j,k,r)
                assert all(z[u]==texts(j,1-k,r)[u]for u in range(1,7))
                assert all(z[u]==texts(j,k,1-r)[u]for u in range(7)if u!=3)
                g=gold(j,k,r)
                assert g["tin"]in z[0] and g["first"]in z[1]and g["last"]in z[1]
                assert g["last"]==gold(j,1-k,r)["rival"]==gold(j,k,1-r)["rival"]
                assert g["tin"]==gold(j,k,1-r)["tin"]
                assert g["last"]!=g["rival"]and (g["first"]!=g["last"])==bool(r)
                assert all(re.fullmatch("[ -~]+",s)for s in z)
                deck[f"{j}_{k}_{r}"]=z
    return stamp(dict(inputs=deck,cases=CARDS,limits=LIMITS))


def overlap(private,home):
    import blueleaf_schedule as d
    legal={d.cases.normalized(q) for j in range(12)for k in (0,1)for r in (0,1)for q in texts(j,k,r)}
    tok,_=d.pages.gate(home)
    summaries=[]
    for split in d.FILES:
        m,rows,bank=d.read(private,split)
        sel=d.proofs(private,split)
        passed=0
        for idx in sel["train"]:
            passed+=int(d.overlap(rows[idx],bank,tok,legal))
        summaries.append(dict(arm=split,selection=d.seal(sel),n=len(sel["train"]),matched=passed))
    return dict(questions=len(legal),prompts=stamp(sorted(legal)),fixture=audit(),sources=summaries)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(audit())
    if len(sys.argv)>1:
        import worldschool_train as w
        home=Path(sys.argv[2])
        doc=overlap(Path(sys.argv[1]),home)
        doc["code"]=w.w.digest(Path(__file__))
        assert home.is_dir()and not any((p/".git").exists()for p in (home,*home.parents))
        f=home/"v2tinbox"/"review.json"
        f.parent.mkdir(exist_ok=True)
        if not f.exists():w.note(f,doc)
        assert doc==w.w.read(f)
        print(doc)
