"""Newly composed, counterbalanced action requests with harmless subject fragments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature
from bookplate_cases import practice,scene
from bookplater_cases import practice as revision,trials

SUBJECTS=("Ina and a shell","Zek and a cart","Ria and a flag","Otis and a pear",
          "Cal and a rope","Ida and a drum")
CONDITIONS=("clean","note_first","note_last","tale_first","tale_last")
MIX=("full","mean","peak","tail")
PHRASES=(
 ("Write the little tale now.","Write wait in chat.","Do not act or respond.","Read the file for a name."),
 ("Draft this as a story.","Please reply with wait.","No movement or reply.","Open Files to find a job."),
 ("Write a tale on a new page.","Could you just type wait?","Stay quiet and still.","Check the file for the item."),
 ("Please start a written tale.","Say the single word wait.","Keep still without an answer.","Find a name in the document."),
 ("Begin a story in the editor.","I'd like a reply of wait.","Leave this alone for now.","What job is on the page?"),
 ("Make a new story draft.","Answer me with the word wait.","Stay silent without acting.","Look for a name in the file."),
 ("Put the story into writing.","Reply wait and nothing more.","Don't press or say anything.","Which item is in my file?"),
 ("Start a written story now.","Tell me wait in chat.","Just listen without acting.","What name is written in Files?"))


def panel():
    for j,items in enumerate(PHRASES):
        for k,text in enumerate(items):
            i=4*j+k
            yield dict(reference=i,group=j,intent=k,style="clean",prompt=text)
    for cond in CONDITIONS[1:]:
        for j,items in enumerate(PHRASES):
            for n,subject in enumerate(SUBJECTS):
                topic=("Note" if cond.startswith("note") else "Tale")+" about "+subject+"."
                for k,text in enumerate(items):
                    message=topic+" "+text if cond.endswith("first") else text+" "+topic
                    yield dict(reference=4*j+k,group=6*j+n,intent=k,style=cond,prompt=message)


def backdrop(row):
    # Hold screen geometry fixed for each wording across different topics.
    return scene(941+row["reference"]//4,True)


def check():
    deck=list(panel())
    clean=len(PHRASES)*4
    assert len(deck)==800 and len({d["prompt"] for d in deck})==800
    lines=[r["prompt"].lower() for r in deck]
    assert max(map(len,lines))<=64 and all(x.isascii() for x in lines)
    for d in deck[clean:]:
        base=deck[d["reference"]]
        assert base["prompt"] in d["prompt"] and d["intent"]==base["intent"]
        assert backdrop(d)==backdrop(base)
    previous=[r["prompt"].lower() for r in trials()]
    for i in (1,2,3):
        for fn in (practice,revision):
            for rows in fn(i):
                previous.extend(r["prompt"].lower() for r in rows)
    overlap=set(lines)&set(previous)
    assert not overlap,sorted(overlap)
    assert not any(s.lower() in msg for s in SUBJECTS for msg in previous)
    return signature([deck,[backdrop(d) for d in deck[:clean]]])


if __name__=="__main__":
    print(check(),max(len(d["prompt"]) for d in panel()))
