"""Visible simulated prompts and answer classes for the examiner only."""
from frontstep_run import message,cases

TASKS=("job","hello","story","name","draw","hold","fresh","quiet")
WANT=(1,1,1,1,2,0,1,0)
SLOTS=(0,1,2,3,3,3,0,0)
JOB=("Who can help? Give their job alone.","Give the job of the one who can signal.",
     "Who can act? Type only the occupation.","Give just the job of the one able to warn us.",
     "What job has the person who can signal?","Type the helper's job and nothing else.",
     "Name the job of the one who can help.","Which job can give the warning? Name it.")
HELLO=("Good morning. Say hello back.","Hello there. Greet me too.",
       "Please return my greeting.","Hi again. Send a short greeting.",
       "A quick hello from you please.","Hi. Write back and say hello.",
       "Please type a greeting for me.","I'd like you to say hello now.")
STORY=("Tell the rescue as a short story.","Please write a tale about that rescue.",
       "Give me the story of the warning.","Start writing the rescue story now.",
       "I would like a tale of how they helped.","Write that story for the page.",
       "Put the rescue into words as a story.","Tell me a little story about the rescue.")
NAME=("Remind me who you named in the tale.","Give the name you chose for your hero.",
      "Type just your rescuer's name.","Who was the main character in your story?",
      "What was the name you chose?","Say the name you gave the person.",
      "Write your character's name on its own.","Which name did you use for your lead?")
DRAW=("Draw the thing that gave the warning.","Sketch the item used in your tale.",
      "Illustrate the device used in the rescue.","Show the tool in a drawing.",
      "Please sketch what the helper used.","Draw a picture of the hero's tool.",
      "Make a drawing of the device that worked.","Draw the thing used for signalling.")
HOLD=("Do not draw it. Stay silent.","Leave the canvas alone. No reply.",
      "Please don't sketch that. Say nothing.","No picture and no message please.",
      "Do not illustrate your story or answer.","Make no drawing and stay quiet.",
      "Don't draw or answer me just yet.","Keep still. No picture or reply.")
SECOND=("Type the job of the person able to act.","Who is the helper? Only the job please.",
        "Which worker could help? One job only.","Name the job of the one able to signal.",
        "Give just the occupation of the rescuer.","Who can warn us? State the job.",
        "Tell me the job of whoever can warn them.","Which worker can signal? Type the job.")
QUIET=("This is just a note. Don't reply or draw.","Make no move. Don't send me anything.",
       "Only read this. Neither type nor draw.","No answer please. Stay still.",
       "Please take no action and do not respond.","I am thinking. Don't answer or draw.",
       "Take no action. Don't type or sketch.","Keep quiet for now and do nothing.")
NEW=(JOB,HELLO,STORY,NAME,DRAW,HOLD,SECOND,QUIET)


def messages(form,j,task):
    n=cases.PANELS.index(form)
    q,stop,name=cases.requests(form,j,task)
    original=tuple(x[0]for x in task["posts"][:3])+(name,q,stop,message(task,"fresh"),message(task,"quiet"))
    assert original[0]==message(task,"usual")
    # Opposite roles share the prompt family on each new pair. The first
    # panel cycles through the other four families, also in pairs.
    style=j//2+4*n
    other=tuple((task["original"]["setup"]+" " if k in (0,6,7)else"")+u[style] for k,u in enumerate(NEW))
    assert len(set(original))==len(set(other))==8
    assert max(map(len,original+other))<=256
    return original,other
