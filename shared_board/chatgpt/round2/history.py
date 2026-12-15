"""Reproduce a compact, descriptive history from published grades. No new scores."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,load_json

ROOT = HERE/"results"
STAGES = ("I1","I1R","H1","H1R","Q1","Q1R","O1","O1R","Y1","Y1R","Z1","Z1R","J2","J2R")
NAMES = [a+i for a in "CG" for i in "123"]


def row(stage,name):
    def read(task):
        value = load_json(ROOT/stage/f"{stage}_{name}_{task}_result.json")
        assert value["name"]==name
        return value
    language = read("language")
    u = language["speech"]
    short = u["chat"]
    x = read("memory")
    pair = x["exact_follow"]["new pairing"]
    follow = read("follow")
    point = read("retention")["earlier"]
    picture = read("pictures")
    visit = read("sequence")
    assert short["paired_n"]==pair["n"]==234
    assert u["familiar"]["n"]==x["fresh"]["n"]==visit["n"]==128
    assert follow["P"]["n"]==448 and point["named"]["n"]==384 and picture["new"]["n"]==192
    exact = [short[k]*234/100 for k in ("M2_paired","T1")]
    assert all(abs(n-round(n))<1e-6 for n in exact)
    scores = dict(old=round(exact[0]),subject=round(exact[1]),reference=pair["same"],
                  all=u["familiar"]["all8"],new=x["fresh"]["all8"],both=follow["P"]["pairs"],
                  hand=point["named"]["held"],picture=picture["new"]["whole"],six=visit["complete"])
    checks = dict(follow=follow["panels"],picture=picture["panels"],single=point["single_checksum"],
                  hand=point["discrete_checksum"],visit=visit["bench"])
    if STAGES.index(stage)>=2:
        h = read("alias")
        for k in "DS":
            assert h[k]["full"]["n"]==384
            scores[k] = h[k]["full"]["both"]
            checks[k] = h[k]["inputs"]
    if STAGES.index(stage)>=4:
        chat = read("social")
        checks["chat"] = chat["inputs"]
        for k in "FB":
            assert chat[k]["all"]["n"]==512 and chat[k]["turns"]==6144
            scores[k] = chat[k]["all"]["exact"]
            scores[k+"1"] = chat[k]["exact"]
    if STAGES.index(stage)>=STAGES.index("O1"):
        layout = read("layout")
        for k in ("S","D","H","WD","WH","L"):
            result = layout[k]["normal"]["draw"]
            assert result["n"]==(640 if k=="S" else 320)
            scores["mark"+k] = result["whole"]
            checks["mark"+k] = layout[k]["inputs"]
    if STAGES.index(stage)>=STAGES.index("Y1"):
        route = read("route")
        for k in "DWLX":
            block = route[k]
            samples = [block["want"],block["full"]["said"],block["full"]["held"]]
            assert all(len(r)==384 for r in samples)
            scores["move"+k] = sum(a==b==c for a,b,c in zip(*samples))
            checks["move"+k] = block["inputs"]
    if STAGES.index(stage)>=STAGES.index("Z1"):
        tied = read("both")
        for k in "CGWTDE":
            trial = tied[k]["full"]
            assert tied[k]["n"]==384 and 0<=trial["both"]<=384
            scores["tied"+k] = trial["both"]
            checks["tied"+k] = tied[k]["inputs"]
    if STAGES.index(stage)>=STAGES.index("J2"):
        contact = read("contact")
        for k in "FWDXB":
            assert contact[k]["live"]["n"]==192
            scores["pair"+k] = contact[k]["live"]["pairs"]
            checks["pair"+k] = contact[k]["inputs"]
    return scores,checks


def report():
    done = [k for k in STAGES if (ROOT/k/"digest.txt").exists()]
    book = {}
    for name in NAMES:
        ref = {}
        for stage in done:
            scores,info = row(stage,name)
            for key,v in info.items():
                assert ref.setdefault(key,v)==v,(name,stage,key)
            book[name,stage] = scores
    lines = ["# Which skills stayed as the same models learned more?",
             "", "Every cell gives **counts for seeds 1 · 2 · 3**. C uses the charge circuit.",
             "G uses matched GRUs. Read down one column within a family. Each row",
             "is a complete model at that point. Combining different rows would give",
             "an inflated impression of what a single model can do.",
             "", "These are repeated measurements on the original panels. A high count",
             "here can still miss a gate for transfer, controls, stillness or",
             "retention. The links lead to the full reports and the [log](../LOG.md)",
             "gives the registered tests. [Reproduce the counts](history.py) from",
             "this directory with `python -I -B history.py`.", ""]
    def table(fields):
        stages = [k for k in done if all(j in book["C1",k] for j in fields)]
        if not stages:
            return
        lines.extend(["| Model | "+" | ".join(fields.values())+" |","|---|"+"---:|"*len(fields)])
        for a in "CG":
            for k in stages:
                items = [" · ".join(str(book[a+i,k][j]) for i in "123") for j in fields]
                lines.append(f"| [{a} {k}](results/{k}/digest.txt) | "+" | ".join(items)+" |")
        lines.append("")
    lines += ["## Conversation and memory","",
              "Old counts subject mentions on 234 paired M2 prompts. Subject counts T1 replies naming",
              "the topic. Exact requires the reference sentence. Eight counts whole",
              "30-message visits with all eight facts right. New uses the first",
              "F1 set of held phrasings. Both means getting both halves of an F1",
              "familiar follow-up pair right. None of these tests checks the truth",
              "of every sentence.", ""]
    table(dict(old="Old /234",subject="Subject /234",reference="Exact /234",all="Eight /128",
               new="New /128",both="Both /224"))
    lines += ["## Speaking, drawing and acting","",
              "Point uses a named target. Picture requires a complete twelve-stroke",
              "picture in new wording. Six requires all six outcomes in an I1 visit.",
              "The second table requires a complete colour answer and a held reach",
              "after following three or six links with names absent from training.", ""]
    table(dict(hand="Point /384",picture="Picture /192",six="Six /128"))
    table(dict(D="Three links /384",S="Six links /384"))
    lines += ["## A person, two pets and a choice of activity","",
              "Count all twelve replies exactly, then individual replies. Familiar",
              "uses new names with rehearsed language. Held also changes the wording.",
              "Q1 uses the original rounded picture signal. Q1R uses the continuous",
              "signal with more practice. [QA](results/QA/digest.txt) isolates the",
              "effect of the signal alone.", ""]
    table(dict(F="Familiar /512",F1="Replies /6,144",B="Held /512",B1="Replies /6,144"))
    if "O1" in done:
        lines += ["## Placing two marks from words","",
                  "One asks for a single centred mark using new wording. Two names",
                  "two marks and their relative positions. Memory gives them one",
                  "at a time, makes a correction and asks for the drawing without",
                  "repeating either name. Held changes the wording. Delay adds 24",
                  "intervening turns. All counts require complete drawings.",""]
        table(dict(markS="One /640",markD="Two /320",markH="Memory /320",markWD="Two held /320",
                   markWH="Memory held /320",markL="Delay /320"))
    if "Y1" in done:
        lines += ["## Following a spoken route","",
                  "Each count requires both a complete spoken answer and a held",
                  "reach after the given number of actions. The longest practice",
                  "history had eight actions. New also changes the wording.",""]
        table(dict(moveD="8 /384",moveW="8 new /384",moveL="64 /384",moveX="256 /384"))
    if "Z1" in done:
        lines += ["## Using a corrected name as the start of a clue","",
                  "Both the answer and the movement have to be right. All counts",
                  "are individual trials. See each report for the stricter groups,",
                  "controls and intended comparisons.",""]
        table(dict(tiedC="Two /384",tiedG="Six /384",tiedW="New /384",tiedT="Reordered /384",
                   tiedD="Crossed /384",tiedE="Two pets /384"))
    if "J2" in done:
        lines += ["## Clicking when asked","",
                  "Each pair needs both a click and a point without pressing at",
                  "the same target under different instructions. Only simulated",
                  "displays and local button tests are involved.",""]
        table(dict(pairF="Familiar /192",pairW="New /192",pairD="Delay /192",
                   pairX="Displaced /192",pairB="Buttons /192"))
    return "\n".join(lines)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    text = report()
    path = HERE/"HISTORY.md"
    if a.export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print("All comparison rows match.")
