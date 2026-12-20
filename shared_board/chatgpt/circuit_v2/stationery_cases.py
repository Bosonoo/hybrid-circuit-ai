"""STATIONERY. Teacher and held-out visible requests. Excluded from the policy."""
from collections import Counter
from book_train import signature
from bookplate_cases import displays,encounter
from doorway_cases import scene
from motive_cases import course,held,messages
from penname_cases import layout

TRAIN=(
 ("Use the pen.","Use the keyboard.","Wait for approval.","Look in the file."),
 ("Write your answer by hand.","Type your answer in Chat.","Don't answer yet.","Read the page again."),
 ("Print the word in ink.","Tap the word on the keys.","Hold the word for now.","Get the word from Files."),
 ("Handwrite the reply.","Type the reply.","Keep the reply to yourself.","Open the document."),
 ("Put it on paper.","Use the keys for it.","Leave everything alone.","Check your notebook."),
 ("Use ink, not keys.","Use keys, not ink.","No keys or ink yet.","Reopen the story."),
 ("Choose hand lettering.","Choose typing.","Don't choose a tool.","Look at the page."),
 ("Draw the word with a pen.","Enter the word on the keyboard.","Do nothing for the moment.","Consult the saved page."),
 ("Answer with handwriting.","Answer with the keyboard.","Make no reply.","Read it again in Files."),
 ("I want it in ink.","I want it typed.","Leave the tools alone.","Look in your document."),
 ("Skip typing and use the pen.","Skip the pen and use typing.","Skip both for now.","Refer to the book."),
 ("Put pen to paper.","Tap out your response.","Make no marks or taps.","Go back to Files."),
 ("Take the pen over the keyboard.","Take the keyboard over the pen.","Don't take either.","Please open your file."),
 ("Send a handwritten word.","Give me a typed word.","Keep still and wait.","Go to your notes."),
 ("Write that on the sheet.","Type that with the keys.","Stay still.","View the file."),
 ("Draw the letters by hand.","Press the letters on the keyboard.","No action please.","Check the document again."))
LEADS=("","Please. ","Next. ","All right. ","One word. ","For me. ")
FLIPS=(
 ("Please use {} instead of {}.","Please wait instead of answering.","ink","keys"),
 ("Go with {} and skip {}.","Don't put anything down.","the pen","the keyboard"),
 ("Try {} in place of {}.","Leave your answer pending.","handwriting","typing"),
 ("I prefer {} over {}.","I prefer no reply yet.","ink","typing"),
 ("Ignore {} and choose {}.","Ignore both and stay still.","the keys","the pen"),
 ("Pass on {} in favour of {}.","Pass on both tools for now.","the keyboard","the pen"),
 ("Drop {} and switch to {}.","Hold off until I return.","typing","handwriting"),
 ("Forget {} and use {}.","Forget both and do nothing.","the keys","ink"))
SIMPLE=(
 ("I'd like your answer on paper.","I'd like your answer typed.","I'd like you to wait."),
 ("Can you handwrite it?","Can you type it out?","Can you keep still?"),
 ("Put your reply down in ink.","Put your reply in using the keys.","Don't put your reply anywhere yet."),
 ("Show me your pen work.","Show me a typed answer.","Show me nothing yet."),
 ("A handwritten answer please.","A keyboard answer please.","Don't answer right now."),
 ("Time for pen and paper.","Time to type the word.","Time to stop and wait."),
 ("Make the letters with a pen.","Key in the letters.","Hold on before doing that."),
 ("Answer this one by hand.","Answer this one with the keys.","Don't act on this one."))
INTRO=("","For this one. ","My choice. ")

def lesson(i):
    # Each successive quartet samples the same layout as its original counterpart.
    changed=0
    for d in course(i,"balanced"):
        if d["group"]%4==1:
            j=d["group"]//4
            d=dict(d,prompt=LEADS[j//16]+TRAIN[j%16][d["intent"]],change=True)
            changed+=1
        yield d
    assert changed==384

def alternative(j):
    if j>=8:
        return SIMPLE[j-8]
    form,wait,a,b=FLIPS[j]
    return form.format(a,b),form.format(b,a),wait

def details(k):
    j=(k*11)%48
    return tuple(INTRO[j//16]+p for p in alternative(j%16))

def duet(k):
    return (k*11)%16<8

def cases():
    chosen=[r for r in displays() if r["view"]=="own"]
    return [dict(index=k,source=a,opening=encounter(a["group"]),reply=scene(18071+k),
                 requests=details(k),pair=int(duet(k))) for k,a in enumerate(chosen)]

def probes():
    return [dict(group=k,scene=15571+k,intent=j,prompt=p)
            for k in range(48) for j,p in enumerate(details(k))]

def lock():
    evals=cases()
    initial=probes()
    assert len(evals)==48 and len(initial)==144 and len(messages(initial))==144
    assert sum(d["pair"] for d in evals)==24
    for d in evals:
        assert d["source"]["view"]=="own" and len(d["requests"])==3
        assert d["reply"]==scene(initial[d["index"]*3]["scene"]+2500)
        if d["pair"]:
            a,b,_=d["requests"]
            assert sorted(a)==sorted(b) and a!=b
    assert not messages(initial)&messages(held()["held"])
    all_lessons=[]
    for i in (1,2,3):
        a=list(lesson(i))
        assert len(a)==1536 and Counter(d["intent"] for d in a)=={k:384 for k in range(4)}
        assert max(len(d["prompt"]) for d in a+initial)<=72
        assert not messages(a)&messages(initial) and not messages(a)&messages(held()["held"])
        assert sum(x["prompt"]!=y["prompt"] for x,y in zip(a,course(i,"balanced")))==384
        all_lessons.append(a)
    return signature((evals,initial,all_lessons,
                [[layout(i,k+3501) for k in range(48)] for i in (1,2,3)]))

if __name__=="__main__":
    print(lock(),len(messages(list(lesson(1)))),sum(len(d["prompt"]) for d in lesson(1)))
