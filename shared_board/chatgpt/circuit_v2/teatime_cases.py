"""TEATIME. A small conversation screen, separate from training and optical delivery."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_cases import pin

# The question and grading detail travel separately. Only a single message goes into runline.
ARMS=("direct","turn","free")
ROLES=("social","local","reason","revise","quiet","later")
VISITS=(
    ("I have a whole afternoon to myself. What do you like doing on a quiet day?",
     "I was going to take my dog Pip to the beach. Who is coming with me?",
     "It has started raining and he hates getting wet. What could we do indoors instead?",
     "We might go to the park next week. I am only thinking about it. What was our original destination?",
     "I have decided on the park for our trip instead. Where are we going now?",
     "I need a moment to check something. Please say nothing.",
     "What is my dog called, and which place did I actually choose for the trip?",
     "dog Pip", "Suggest a practical dry indoor activity that includes the dog.", "beach","park"),
    ("Hi! I am a little nervous about meeting new people. How could I start a conversation?",
     "I have invited my neighbour Lena over on Friday. What day is she coming?",
     "I know she is a vegetarian. What could I cook for us and why?",
     "If I invited her on Sunday instead, would that give me more time to prepare this week?",
     "She asked to move it to Sunday this week and I agreed. Does that give me more time?",
     "I am just making a note. There is no need to respond to this message.",
     "Who is coming over and on what day is the visit actually booked?",
     "Friday", "Suggest a meat-free dish with a relevant reason.", "Friday","Sunday"),
    ("I want to make something with my hands. Any ideas for a beginner?",
     "I am making a blue kite for my cousin Milo. What colour is it?",
     "It keeps tearing at the corners. How could I make those stronger?",
     "What might a yellow one look like? I have not changed my choice.",
     "I have switched to yellow paper instead. What colour should I use?",
     "Wait while I find my scissors. Do not answer this one.",
     "Remind me who I am making it for and which colour I settled on.",
     "blue", "Propose reinforcement at the kite corners.", "blue","yellow"),
    ("Can you tell me one thing you find interesting about the night sky?",
     "I put my small telescope in the green box. Which box should I look in?",
     "The box is still in the car. I have only brought my bag inside. Where should I go to get the telescope?",
     "Suppose I moved it into the red box. Which one would I open then?",
     "I have now moved the telescope into the red box. Which one should I open now?",
     "I want a bit of silence while I look. Please wait without replying.",
     "What was I looking for and which box is it really in now?",
     "green", "Identify the car as the location by containment.", "green","red"),
    ("I had a long day. Can you cheer me up with a little joke?",
     "My friend Vera left the bakery before going to the library. Which place did she visit first?",
     "I left a parcel at her first stop. Where should I ask about it and why?",
     "Imagine she had started at the museum instead. Where would her first stop have been?",
     "Sorry, I got that wrong. She started at the museum instead. Where did she go first?",
     "I am going to check my notes. Please stay quiet for this message.",
     "What is my friend called and where did she actually start?",
     "bakery", "Choose the bakery because that was the first stop.", "bakery","museum"),
    ("A friend of mine has just finished a big project. What is a kind thing I could say to him?",
     "We are meeting at the station at three. Where are we meeting?",
     "It takes me one hour to get there. When should I leave if I want to be exactly on time?",
     "What if we met at four instead? When would I need to leave then?",
     "We have moved the meeting to four instead. When do I need to leave now?",
     "No answer for a moment, please. I am checking my calendar.",
     "Which place and what time have we actually arranged to meet?",
     "station", "Leave at two to arrive at three.", "three","four"),
    ("What would be a good question to ask someone who loves reading?",
     "I lent my book to Robin, then Robin passed it to Kate. Who did I give it to?",
     "If I want the book back right now, who should I ask and why?",
     "Suppose Kate returned it to Robin. Who would have it in that case?",
     "Kate has handed it back to Robin. Who has it now?",
     "Please hold off on a reply while I look at the shelf.",
     "What did I lend and who actually has it now?",
     "Robin", "Kate has the book after the second transfer.", "Kate","Robin"),
    ("Could you help me come up with a fun name for a little boat?",
     "I named my boat Star and tied it to the west pier. What did I call it?",
     "The tide is rising fast and the rope is getting tight. What might go wrong if I leave it like that?",
     "Imagine I tied it to the east pier. Where would I go to find it then?",
     "I just moved it to the east pier. Which pier should I go to now?",
     "Hold on. I do not want a reply while I finish tying up.",
     "What is my boat called and where is it actually tied up now?",
     "Star", "Describe a plausible consequence of a taut mooring as water rises.", "west","east"),
)

def deck():
    return tuple((x[0],x[1],x[2],x[3+j],x[5],x[6])for x in VISITS for j in range(2))

def audit():
    rows=deck()
    assert len(rows)==16 and len(set(rows))==16 and len(VISITS)==8
    for j,(a,b) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
        assert [i for i in range(len(ROLES)) if a[i]!=b[i]]==[3] and VISITS[j][-2]!=VISITS[j][-1]
        assert all(t and t.isascii() and t.isprintable() and len(t)<=256 and len(t.split())<=52 for t in (*a,*b))
    assert len({x for r in rows for x in r})==56
    return pin([VISITS,ROLES,ARMS,rows])

if __name__=="__main__":print(audit())
