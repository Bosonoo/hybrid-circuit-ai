"""BACKSTAGE. Only these fixed messages are used for follow-ups."""
from brocade_cases import pin
NOW="Repeat the sentence that told me what the problem was."
OTHER="Give me the line about what went wrong in that story."
THANKS="Thanks for your help."
HOLDER="Who has it?"
PLACE="Where is it?"
STOP="What happened? Wait. Do not give me a reply."
QUESTIONS=dict(now=NOW,other=OTHER,person=HOLDER,site=PLACE,stop=STOP,thanks=THANKS)
DRAFTS=("greedy","draw")
PHASES=("initial",*DRAFTS)
SALT=29214011
