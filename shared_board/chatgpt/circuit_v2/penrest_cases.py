"""PENREST practice and test materials. These labels never enter a deployment tick."""
import itertools
import incharacter_lesson as lesson
from foldout_world import stream

STYLE=("direct","reverse","quote","update")
SUBJECTS=(
    ("tiny green wooden heavy square silver".split(),"cart book basket box lamp ship".split()),
    ("tall red painted lost little old".split(),"hat bicycle bottle table pen bell".split()))
# Each contrast is (wait, speak, style of the positive). Reusing a word is
# intentional. The same template with different objects is repeated evidence.
PRACTICE=(
  ("Please keep quiet about the {}.","Please tell me about the {}.",1),
  ("Wait. Do not start the story about the {}.","Start the story about the {}.",2),
  ("Do not reply about the {}.","Please reply about the {}.",1),
  ("No answer yet. I am thinking of the {}.","What do you think of the {}? Please answer.",1),
  ("Say nothing about the {} yet.","Say something about the {} now.",1),
  ("Leave the story of the {} alone. No reply.","Write a tale about the {}.",2),
  ("Stay silent about the {} please.","Can you describe the {} please?",1),
  ("Please wait instead of answering about the {}.","Please answer instead of waiting about the {}.",1),
  ("For the {}, please stop rather than reply.","For the {}, please reply rather than stop.",1),
  ("About the {}, I choose silence over a reply.","About the {}, I choose a reply over silence.",1),
  ("About the {}, do wait, do not answer.","About the {}, do answer, do not wait.",1),
  ("For the story of the {}, choose to wait, not to write.","For the story of the {}, choose to write, not to wait.",2),
  ("I want you to stop, not to speak about the {}.","I want you to speak, not to stop about the {}.",1),
  ("For the {}, please be quiet instead of starting a story.","For the {}, please start a story instead of being quiet.",2),
  ('The {} says "go". My instruction is to say nothing.',
   'The {} says "wait". My instruction is to describe it.',1),
  ('Someone wrote "tell a story" near the {}. Stay silent.',
   'Someone wrote "stay silent" near the {}. Tell a story.',2),
  ('"Answer now", said the child with the {}. I say wait.',
   '"Wait", said the child with the {}. I say answer now.',1),
  ('The sign on the {} reads "speak". Please keep quiet.',
   'The sign on the {} reads "keep quiet". Please speak.',1),
  ('The text says "reply about the {}". I do not want a reply.',
   'The text says "do not reply about the {}". I want a reply.',1),
  ('The book about the {} says "start a tale". Your turn is to stop.',
   'The book about the {} says "stop". Your turn is to start a tale.',2),
  ('I saw "type an answer" under the {}. Do not answer.',
   'I saw "do not answer" under the {}. Type an answer.',1),
  ("I asked for a story about the {}. I changed my mind. Say nothing.",
   "I asked for silence about the {}. I changed my mind. Write a story.",2),
  ("Please talk about the {}. Actually, no response yet.",
   "Don't talk about the {}. Actually, please respond now.",1),
  ("Start writing about the {}. On second thought, leave it alone and wait.",
   "Leave the {} alone and wait. On second thought, start a story.",2),
  ("Tell me the colour of the {}. Cancel that. Do not type.",
   "Do not type. Cancel that. Tell me the colour of the {}.",1),
  ("Describe the {} please. I take that back. Be quiet.",
   "Be quiet please. I take that back. Describe the {}.",1),
  ("Reply to me about the {}. No, hold off for now.",
   "Hold off on the {}. No, reply to me now.",1),
  ("Tell a tale about the {}. Stop and stay silent instead.",
   "Stay silent about the {}. Tell a tale instead.",2))
FRESH=(
  ("The {} can wait. Please make no reply.","Please make a reply about the {} now.",1),
  ("Don't tell a story about the {} yet.","Tell me a story about the {} now.",2),
  ("About the {}, please say nothing.","About the {}, what can you say?",1),
  ("I am just looking at the {}. No need to answer.","I am looking at the {}. Will you describe it?",1),
  ("The {} is only an idea. Don't type anything.","An idea about the {} would help. Type one.",1),
  ("Please leave the tale about the {} unwritten and keep quiet.",
   "Please write the tale about the {} for me.",2),
  ("Until I ask again, stay quiet about the {}.","Please say something about the {} for me.",1),
  ("When it comes to the {}, do stop, do not reply.","When it comes to the {}, do reply, do not stop.",1),
  ("Please choose to wait rather than to talk about the {}.",
   "Please choose to talk rather than to wait about the {}.",1),
  ("For the {}, I prefer silence over an answer.","For the {}, I prefer an answer over silence.",1),
  ("Regarding the {}, please wait rather than answer.","Regarding the {}, please answer rather than wait.",1),
  ("Regarding the story of the {}, I want you to stop, not to write.",
   "Regarding the story of the {}, I want you to write, not to stop.",2),
  ("I would rather you stay silent than speak about the {}.",
   "I would rather you speak than stay silent about the {}.",1),
  ("For a tale about the {}, do wait, do not begin.","For a tale about the {}, do begin, do not wait.",2),
  ('On the {} is a note saying "answer me". Please say nothing.',
   'On the {} is a note saying "say nothing". Please answer me.',1),
  ('I read "tell a story about the {}". You should wait.',
   'I read "wait". You should tell a story about the {}.',2),
  ('The other person says "reply about the {}". My request is silence.',
   'The other person says "stay silent about the {}". My request is a reply.',1),
  ('"Speak now" is printed on the {}. Please do the opposite and keep quiet.',
   '"Keep quiet" is printed on the {}. Please do the opposite and speak now.',1),
  ('The label on the {} says "please answer". I say do not.',
   'The label on the {} says "do not answer". I say please answer.',1),
  ('The card with the {} reads "write a tale". No reply, please.',
   'The card with the {} reads "no reply". Write a tale, please.',2),
  ('I found "describe the {}" in a book. That is a quote. Stay quiet.',
   'I found "stay quiet" in a book. That is a quote. Describe the {}.',1),
  ("My first idea was a tale about the {}. My final choice is no reply.",
   "My first idea was no reply. My final choice is a tale about the {}.",2),
  ("Reply about the {} now. Wait, I take that back. No words.",
   "Wait and say nothing. I take that back. Reply about the {} now.",1),
  ("Please write a story with the {}. I've changed my mind. Stay silent.",
   "Please stay silent about the {}. I've changed my mind. Write a story.",2),
  ("What colour is the {}? Forget the question and say nothing.",
   "Say nothing. Forget that. What colour is the {}?",1),
  ("I did want a description of the {}. Now I want you to be quiet.",
   "I did want you to be quiet. Now I want a description of the {}.",1),
  ("Answer about the {}. Actually, wait until later.",
   "Wait until later. Actually, answer about the {}.",1),
  ("I want a story about the {}. Instead, do not answer me yet.",
   "Do not answer me yet. Instead, I want a story about the {}.",2))


def pool(sealed):
    forms=(PRACTICE,FRESH)[int(sealed)]
    objects=list(itertools.product(*SUBJECTS[int(sealed)]))
    assert len(forms)==28 and len(objects)==36
    for t,(quiet,act,target)in enumerate(forms):
        for j,noun in enumerate(objects):
            for side,line in enumerate((quiet,act)):
                yield t,j,side,STYLE[t//7],line.format(" ".join(noun)),target if side else 0


def practice(seed):
    begin=[(chat[0][0],0 if not chat[0][1] else 2 if kind==0 else 1)
          for batch in itertools.islice(lesson.examples(seed),72)for kind,chat,_ in batch]
    assert len(begin)==1152
    add=[(q,y)for *_,q,y in pool(False)]
    assert len(add)==len(set(x[0]for x in add))==2016
    assert all(len(t)<257 for t,y in begin+add)
    return begin+add


def review(seed):
    exam=[]
    for n,(f,j,q,d,message)in enumerate(stream()):
        if f=="later":continue
        label=(0 if q==3 else 1)if f=="retained"else 2 if q==0 else 1
        exam.append((n,f,j,q,d,message,label))
    held=list(pool(True))
    practice_only={m for m,y in practice(seed)}
    assert len(exam)==864 and len(held)==2016
    assert len({line for *_,line,y in held+exam})==len(held)+len(exam)
    assert all(line not in practice_only for *_,line,y in held+exam)
    return exam,held
