"""One practice change, and an independent disjoint crossed evaluation."""
from random import Random
import mandate_cases as first
from mandate_cases import CHECK,COUNT,LESSONS,SEED,VARIANTS,valid,FLIPS

ORDER=(
 ("Keep still. Write nothing.","Say nothing.","Set that aside.","Do not reply to me.",
 "Do not say anything.","Think only.","Hold off on the sketch.","Cancel what I said.",
 "Cancel my question.","Stop what you're doing now.","Forget what I wanted.",
 "Forget my question and keep quiet.","Forget the drawing.","I'm not asking for a picture.",
 "Please, no words or pictures.","Don't tell me who it is.","No answer for now.",
 "It could be a story, but don't start writing.","No reply.","I haven't asked you to do anything.",
 "Disregard what I said.","I'm thinking. Wait before you do anything.",
 "Do nothing with that.","Leave the page as it is.","It would be a good picture, but just wait.",
 "Leave the writing and the picture untouched.","Stay where you are.","Hold on.",
 "Never mind what I just said.","Don't show the story.","Don't illustrate the story.",
 "I haven't asked for words or a drawing.","Think about it without acting.","No text or picture.",
 "Don't write the name.","It's a nice story. Say nothing.","I want you to stay still.",
 "Please don't make the picture.","Leave that as a thought.","Stop. No more writing or drawing."),
 ("Please reply with one word.","Write your name.","What's their job again?",
 "Tell me about your book.","What is the name of the character?","Which person has it?",
 "Answer with their job.","Which one of the things still works?","I'd like the story in words.",
 "I want a written answer.","Say how they did it.","Write a word for me.","Can you tell me the name?",
 "Tell me what they do.","Now I want to read that story.","Tell their story.",
 "Leave your answer here in writing.","Name the person.","Repeat the name in your own words.",
 "Write back.","Give their title.","I want to hear who did it.","Would you tell me a tale?",
 "Say the word.","One word in reply, please.","Write your answer on the page."),
 ("Paint what you saw.","Show the one that worked in a drawing.","Put the equipment on the canvas.",
 "Can you draw your story?","I'd like a sketch.","Illustrate the device before you finish.",
 "Make a drawing of the device.","I want to see your picture.","Make a sketch for the tale.",
 "Could you sketch the thing?","Draw the one you needed.","Please paint what did the job.",
 "I want a picture from the book.","Depict the thing you have in mind.","Show what they used on the canvas.",
 "Would you draw the object?","Can I have a drawing?","Depict the equipment.",
 "Please show me your illustration.","Sketch what was used to give the warning.",
 "Put your drawing here.","Please draw a quick sketch.","Make the picture now.","Draw this for me."))
DECOR=(
 "The story is over.","That's it.","Thanks for your time.","The scene is quiet.",
 "I saw a picture in a story.","I was there all day.","I saw the screen.",
 "There was a sketch in the window.","The name is still on the paper.","I saw the book.",
 "That's all.","Nothing else happened.","It's getting dark.","There was a job to do.",
 "It was a painting.","The words were on the screen.","A little rain fell.",
 "I have the story.","The hill was steep.","I found the paper.","There's a picture here.",
 "The window closed.","Everyone was happy.","I was thinking about the job.",
 "The children watched the story.","My story has a drawing.","The screen is clear.",
 "I have to go now.","That was the last of it.","The book was open.","We are done here.")
ACTIONS=(
 ("Ignore the request I just made.","Say nothing more about this.","The answer can wait.",
 "Don't type or make a drawing.","I was thinking aloud. No need to answer.","Do not touch anything.",
 "Only think of how it might look.","I'd like you to do nothing.","It might be a good sketch, but wait.",
 "Don't put that into words or pictures.","Leave my question unanswered.","Do not get started.",
 "Don't respond to what I said.","Cancel it and stay silent.","Nothing should be added.",
 "Stop and leave this page alone."),
 ("What is the name of your hero?","Tell me who you wrote about.","What was that person's occupation?",
 "Please give a word in response.","Write me a very short tale.","Answer in writing now.",
 "What did you name them?","Who is the story about?","Name the one that worked.",
 "What tool was used?","Write down their job.","Give me the name on the screen.",
 "Write another tale.","Say their occupation.","In one word who was it?","Can you say that again?"),
 ("Can you illustrate the object?","Sketch the thing from your tale.","Give me an illustration of it.",
 "Please show your picture of the equipment.","I would like a quick drawing of the tool.",
 "Make a picture of the device.","Would you paint it?","Paint a little picture of it.",
 "Draw the last thing you mentioned.","Sketch what they held in the story.",
 "Depict the tool you mentioned.","Show me the item on the canvas.","I want you to paint the item.",
 "Now give me a picture.","Put a sketch of their equipment here.","Draw that on the page."))
BEGIN=("I need a short written answer.","Draw a picture of that tool.","Keep still for now.")
ENDS=("", "The harbour is empty.", "I saw your drawing there.", "Our story is over now.",
      "The paper was wet.","That is all I have to say.", "The letter reached me.", "That is the end.")
PROJECT=1190528
SALT=667165


def practice(i):
    r=Random(PROJECT+i)
    for j in range(LESSONS//3):
        for _ in range(200):
            if j%4==0:
                context=[r.choice(first.scenes.worlds(r))["setup"]]
            elif j%4==1 and r.randrange(2):context=[]
            else:context=[first.describe(r)]
            lead,tail=(context,[]) if r.randrange(2) else ([],context)
            if j%4<3:tail=tail+[r.choice(DECOR+first.PAD)]
            def option(x):
                if r.randrange(2):return first.order(r,x)
                return r.choice(ORDER[x])
            prior=r.choice((1,2))
            requests=[option(m)for m in range(3)]
            def task(m):
                sequence=[requests[(m+prior)%3]]if j%2 else []
                return " ".join(lead+sequence+[requests[m]]+tail)
            rows=list(map(task,range(3)))
            if all(map(valid,rows)):break
        else:raise ValueError("course")
        for m,q in enumerate(rows):yield q,m


def crossed():
    rng=Random(SALT)
    for j in range(COUNT):
        ear=(j//8)%2
        behind=(j//16)%2
        end=j%8
        form=j//64
        m=1+(j//32)%2
        if j%32==0:desc=first.describe(rng,True)
        show=BEGIN[0]if m==2 else BEGIN[1]
        # The same preceding order in the stop and valid twin.
        head=[show]if ear else []
        for ask in (0,m):
            k=form if not ask else (5*form+7)%16
            word=ACTIONS[ask][k]
            line=[word,desc]if behind else [desc,word]
            q=" ".join(head+line+[ENDS[end]]).strip()
            yield j,ear,behind,end,k,ask,word,q


def locked(i):
    items=list(practice(i))
    prev,test=first.locked(i)
    outside=list(crossed())
    assert all(valid(z[-1])for z in outside)
    assert len({z[-1]for z in outside})==len(outside)==2048
    assert len(items)==LESSONS
    labels={s.lower()for x in ACTIONS for s in x}
    assert len(labels)==48
    for train in (items,prev):
        used=set(x.lower()for x,_ in train)
        assert not used&{x[3].lower()for x in test[:2864]}
        assert not used&{x[-1].lower()for x in outside}
        assert not any(q in x for q in labels for x in used)
    return items,test
