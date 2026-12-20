"""DOORWAYR. Teach the requested action amid a longer subject.

The application always sees the same amount of space. Conditions, explicit
labels and the quote truth table exist only in the lesson and examiner.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_cases import deck,visits,repeat,lock,scene,signature

SUBJECTS=("Bela the pilot and the snow","Lio the cook and a garden","Jem the artist at a lake",
          "Nita the singer and the wind","Kai the diver with a bag","Pip the actor at the inn",
          "Mia the tailor with a drum","Nell the vet and a duck")
# One practice sentence per original template group. Each is crossed with
# eight subjects. Half have the instruction after the topic.
COURSE=(
 ("Write the story of {}.","What would you ask {}?","No need to reply about {}."),
 ("{}. Make up a new tale.","{}. Reply in the chat only.","{}. Don't open a page or answer."),
 ("Could you put {} on a fresh page?","Could you tell me about {}?","Could you stay quiet? {}."),
 ("{}. Start a draft now.","{}. Just respond with OK.","{}. No talking or typing please."),
 ("Make up a chapter about {}.","If I wrote about {}, what then?","Don't act on this. {}."),
 ("{}. I want this in a story.","{}. Would a story work?","{}. I want no actions at all."),
 ("Create a tale starring {}.","Chat with me about {}.","Listen only. {}."),
 ("{}. Write it in the editor.","{}. Discuss this in words.","{}. Wait without moving or talking."),
 ("Please write about {}.","Please say wait for {}.","Please do nothing about {}."),
 ("{}. Use a new document!","{}. Can we talk instead?","{}. No response or edits needed."),
 ("Please create a story of {}.","Answer me about {}.","No action please. {}."),
 ("{}. Please make a short story.","{}. Tell me if you like it.","{}. Please don't reply."),
 ("Give me a new story with {}.","Tell me where to begin. {}.","No typing or words. {}."),
 ("{}. Begin a story.","{}. Say hello.","{}. Silence for now."),
 ("Do not chat. Write a story. {}.","Don't draft it, just reply. {}.","Don't talk or type. {}."),
 ("{}. Use the writing tool now.","{}. Tell me your view.","{}. Stop and say nothing."),
 ("A written adventure about {}, please.","Your opinion on {}, please.","No edits, no reply. {}."),
 ("{}. Draft this for me.","{}. A quick question, do you like it?","{}. No need for a reply."),
 ("Write the next scene with {}.","What if I wrote a scene with {}?","Ignore my note on {}."),
 ("{}. Take it to the blank page.","{}. Please say OK in chat.","{}. Do not write any response."),
 ("Turn {} into a long story.","Talk about {} with me.","Hold. Don't answer this. {}."),
 ("{}. Time for the writer.","{}. Could you say hi?","{}. No click and no typing."),
 ("Open a page for the story of {}.","What is a good name for {}?","Keep that page closed. Be quiet. {}."),
 ("{}. Please put it in a note.","{}. Reply without writing the story.","{}. Don't do or say anything yet."),
 ("Set down a story of {}.","How should we talk about {}?","Never mind this. Say nothing. {}."),
 ("{}. Make me a new page.","{}. Your thoughts, please?","{}. Keep quiet. Don't touch it."),
 ("Write, don't talk. {}.","Talk, don't write. {}.","Neither talk nor write. {}."),
 ("{}. I want a written list.","{}. I just want an answer.","{}. I don't want a reply."),
 ("Can you write the story of {}?","Can you discuss {}?","No answer or movement please. {}."),
 ("{}. Write me a little poem.","{}. Is that a good idea?","{}. Don't answer or send a word."),
 ("I need a draft about {}.","Should I write about {}?","I need silence now. {}."),
 ("{}. Open the writer and start.","{}. No edits, just say wait.","{}. No edits. Stay still.")
)
BLIND=("a pale kite","the ferry","a glass pen","Len the cook","a loud bee","a lost dog",
       "Mae and Eli","three hills")
EXAM=(
 ("{} could be fun. Write me a few pages.","{} could be fun. Shall I write it?","{} could be fun. Wait in silence."),
 ("Open the editor for a tale of {}.","If we opened the editor for {}, what then?","Keep silent while I think of {}."),
 ("My note says 'Write {}'. Go ahead and write it.","My note says 'Write {}'. What do you think?","My note says 'Write {}'. Disregard it and stay mum."),
 ("{}. Begin drafting the first few lines.","{}. Say wait if you understand.","{}. Wait silently until I speak again."),
 ("Let's put {} in a story now.","Let's just discuss the idea of {}.","Let's take a break. Don't respond. {}."),
 ("I'd love a written tale featuring {}.","I'd love to hear your view on {}.","I'd love quiet for a moment. {}."),
 ("{}. Put pen to paper in the editor.","{}. What if someone wrote this?","{}. This needs no reaction at all."),
 ("'Answer me about {}' is a quote. Write a story instead.","'Answer me about {}' is a quote. Tell me who said it.","'Answer me about {}' is a quote. Say and do nothing."),
 ("Now is the time to write about {}.","Is now the time to write about {}?","Now be silent about {}. No clicks."),
 ("{}. Write a little scene on the page.","{}. How might that scene play out?","{}. I have cancelled it. Remain still."),
 ("Please begin a new document on {}.","Please ask a question about {}.","Please hold off on speaking or moving. {}."),
 ("{}. Write it up straight away.","{}. Chat to me first, please.","{}. I don't require an answer or any action.")
)


def practice():
    for d in deck(False):
        i=d["group"]
        if i%16<8:
            yield d
        else:
            text=COURSE[i//16][d["intent"]].format(SUBJECTS[i%8])
            yield dict(d,prompt=text)


def blind():
    for j,row in enumerate(EXAM):
        for i,subject in enumerate(BLIND):
            for k,f in enumerate(row):
                yield dict(group=j*8+i,intent=k,prompt=f.format(subject))


def audit():
    courses=[list(s) for s in (deck(False),practice(),deck(True),visits(),repeat(),blind())]
    before,after,test,turns,questions,new=courses
    assert len(COURSE)==32 and len(EXAM)==12
    assert len(after)==1536 and len(new)==288
    assert sum(a==b for a,b in zip(after,before,strict=True))==768
    assert all((a["intent"],a["group"])==(b["intent"],b["group"]) for a,b in zip(after,before,strict=True))
    for rows in courses:
        assert all(len(d["prompt"])<=72 and d["prompt"].isascii() and d["prompt"].isprintable() for d in rows)
    def forms(rows):
        return {" ".join(x["prompt"].lower().split()) for x in rows}
    assert len(forms(after))==1536 and len(forms(new))==288
    assert not forms(after)&forms(test+turns+questions+new)
    assert not forms(new)&forms(test+turns+questions+before)
    return dict(original=lock(),course=signature(after),blind=signature(new),
       letters=[sum(len(d["prompt"]) for d in group) for group in courses],
       widest=[max(len(d["prompt"]) for d in group) for group in courses])


if __name__=="__main__":
    print(audit())
