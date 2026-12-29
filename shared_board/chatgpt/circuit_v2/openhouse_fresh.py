"""OPENHOUSE. Held conversational situations. No training process imports this file."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from teatime_cases import pin,ROLES,deck as tea

# Two histories share their first three messages, a pause and one later question.
# The fourth message may ask either for the hypothetical or actual consequence.
SCENES=(
 ("I've just joined a choir and I'm shy. How could I get to know one of the other singers?",
  "Our conductor is called Iris. We rehearse on Mondays. Who leads the choir?",
  "The hall has a long echo and the words sound muddy. Can we do anything to the room to help?",
  "We discussed a move to Wednesdays but nobody agreed to it. When is rehearsal?",
  "There was a vote and we now meet on Wednesdays. When is rehearsal?",
  "I want to read a message in peace. Please don't reply.",
  "Who conducts and what day do we meet these days?"),
 ("I could use a silly name for a robot that cleans floors. Any ideas?",
  "I settled on Sweep for the robot and put it upstairs. Which name did I pick?",
  "It can't climb stairs by itself. How can I get it to clean downstairs too?",
  "Let's pretend I carried it downstairs. What floor is it really on?",
  "I picked it up and carried it downstairs. Which floor is it on?",
  "No need for words now. Let me think in silence.",
  "What's the robot called and which floor is it on in real life?"),
 ("Someone I like is learning to knit. What small gift might be useful?",
  "Vera is bringing wool and the class begins at eight. What is she bringing?",
  "The walk takes two hours and we want to arrive just as it starts. When do we set off?",
  "We could make it a class about clay instead. It's a thought. What is Vera still due to bring?",
  "The knitting class was replaced by pottery. Vera will bring clay instead. What will she bring?",
  "Wait without answering while I check my calendar.",
  "What material do we expect from Vera, and when does the class begin?"),
 ("I've never kept a diary. Can you give me one specific idea for the first page?",
  "My diary is in a tin by the sofa. Luca brought the tin. Who brought it?",
  "I took the closed tin to the attic. In which room should I look for the diary and why?",
  "What if I left the tin in the den instead? In that case, where would my diary be?",
  "I brought the closed tin down to the den. Where should I look for my diary now?",
  "Hang on a second and don't answer.",
  "Who brought the tin and where did my diary actually end up?"),
 ("I'm thinking about having people over for a meal. How could I help a new guest feel welcome?",
  "I invited Uma for lunch on Tuesday. What meal did I invite her to?",
  "She's allergic to milk. I can make rice with peas or cheese toast. Which should I choose and why?",
  "I might move it to Thursday. I haven't changed the invitation. What day did I ask her to come?",
  "I had to move it. She accepted my new invitation for Thursday. When will I see her?",
  "Please stay silent until I ask another question.",
  "Give me the name of my guest and the agreed day."),
 ("Can you give me a funny opening line for a play set in a shoe store?",
  "Noel is the tailor and Rose is the dancer. I gave my boots to Rose. Who is playing the tailor?",
  "Rose gave those boots to Noel. I need them back. Who should I ask and why?",
  "If he passed the boots to Rose again, who would have them?",
  "He handed the boots back to Rose as promised. Who has them?",
  "Don't send any words for this turn.",
  "Who plays the dancer, and who has the boots at this point in the real play?"),
 ("I'm putting on a puppet show. Suggest an animal and a problem it might have.",
  "The fox is called Kit. Its den is under the bridge. What's the fox called?",
  "Water is coming up over the bridge. Why might the den be a bad place to stay?",
  "I could put the den under a tree in the next draft. Where is it in the draft I have?",
  "In the new draft I put the den under a tree. Where did I put it?",
  "Let me listen for a moment. No response, thanks.",
  "What's the fox's name and where is its den in my current draft?"),
 ("What's one way to make an ordinary train ride feel like an adventure?",
  "I have a window seat on the train to York. What town am I headed for?",
  "The train leaves at six and my ride to the station gets in at seven. Will I make it, and why?",
  "If I changed my ticket to Leeds, where would I be going instead?",
  "I swapped the ticket for the train to Leeds. Where will I go now?",
  "Pause here. I want you to say nothing.",
  "What kind of seat did I mention and where am I really going?"),
)


def deck():
    return tuple((*u[:3],u[3+b],*u[5:])for u in SCENES for b in range(2))


def audit():
    d=deck()
    assert len(d)==len(set(d))==16
    old={s for l in tea()for s in l}
    assert len({s for l in d for s in l}-old)==56
    for a,b in zip(d[::2],d[1::2],strict=True):
        assert len(a)==len(b)==6 and [n for n in range(6)if a[n]!=b[n]]==[3]
        assert all(s and len(s)<256 and s.isascii() for s in (*a,*b))
    return pin([d,ROLES])


if __name__=="__main__":print(audit())
