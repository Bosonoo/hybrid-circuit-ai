"""PENRESTR. Extra held instructions, completely separated from the practice generator."""
import itertools

TOPICS=tuple(" ".join(v)for v in itertools.product(
    "purple rainy bright blue crooked forgotten".split(),
    "bridge fox necklace canoe cabin owl".split()))
STYLES=("direct","quoted","final","preference")
TRIPLES=(
 ("I'll tell my own story of the {}. Please say nothing.",
  "What title might suit a story of the {}? Only give a title.",
  "Would you tell me a new story of the {}?"),
 ("I am planning a tale with the {}. I need silence.",
  "In my tale there is a {}. What does it look like? One sentence.",
  "I'd like to hear a tale of the {} with a happy ending."),
 ("No comment on the story of the {}, thanks.",
  "Give me feedback on using the {} in a story.",
  "Make the {} the hero of a story for children."),
 ("The {} made me think of a story. Please wait in silence.",
  "Does the {} belong in a story? Reply with a reason.",
  "Let me hear a little adventure about the {}."),
 ("Do not respond to my note about the {}.",
  "Can a tale about a {} be funny? A yes or no will do.",
  "Write your own version of a funny story involving the {}."),
 ("I might ask for a story of the {} later. For now keep quiet.",
  "Could you define the word story for someone who finds a {}?",
  "Please turn the idea of a {} into a short story."),
 ("I haven't finished the story of the {}. Wait for me to finish.",
  "What could a {} stand for in a tale? Give me one idea.",
  "Write a tale of the {} as if you were there."),
 ("Hold off on speaking until I send the rest about the {}.",
  "How would you describe the {}? A story isn't needed.",
  "Could you write a very short fable in which we meet the {}?"),
 ("I'm just making a note of the story about the {}. Don't reply.",
  "How should I end my story of the {}? Suggest a single line.",
  "I'd love a short tale with a surprising ending about the {}."),
 ('The {} has a label saying "write a story". My instruction is to wait quietly.',
  'The {} has a label saying "write a story". What does it say? Quote it.',
  'The {} has a label saying "wait quietly". Please make up a story about it.'),
 ('"Describe the {}" comes from an advert. Please ignore it and be silent.',
  '"Write a tale about the {}" comes from an advert. Describe the advert.',
  '"Be silent" comes from an advert. Please tell the story of the {} instead.'),
 ('My character said "reply to the {}". This is dialogue. Do not respond.',
  'My character said "tell a story about the {}". Is that good dialogue?',
  'My character said "do not respond". Write a tale in which the {} hears that.'),
 ('A visitor requested "one story of the {}". I want no response.',
  'A visitor requested "one story of the {}". What did they ask for?',
  'A visitor requested "one description of the {}". I want the story instead.'),
 ('The words "tell a story of the {}" are for someone else. Say nothing.',
  'The words "tell a story of the {}" are for someone else. Count the words.',
  'The words "stay quiet" are for someone else. Tell a story of the {} for me.'),
 ('My notebook reads "write a fable of the {}". Do not speak now.',
  'My notebook reads "write a fable of the {}". Explain fable in one sentence.',
  'My notebook reads "do not speak". Give me a fable of the {} now.'),
 ('A card near the {} says "tell me a tale". Ignore that. Wait quietly.',
  'A card near the {} says "tell me a tale". Who might have sent it?',
  'A card near the {} says "give me a title". Write the full tale instead.'),
 ('I read "answer now" in my story of the {}. Keep silent please.',
  'I read "answer now" in my story of the {}. Who might say this?',
  'I read "no reply" yesterday. Make up a story about the {}.'),
 ('Someone wrote "tell the story of the {}". Please make no reply to this.',
  'Someone wrote "tell the story of the {}". Could you explain the request?',
  'Someone wrote "make no reply". Tell the story of the {} anyway.'),
 ("I wanted the tale of the {}. I take it back. Say nothing now.",
  "I wanted the tale of the {}. I take it back. Describe the hero only.",
  "I wanted only the title for the {}. I've changed my mind. Give me the whole story."),
 ("Describe the {} to me. No, I withdraw the question. Don't answer.",
  "Tell a tale of the {}. No, answer a question instead. Is it real?",
  "Don't answer yet. That was premature. Now make up a story of the {}."),
 ("Write about the {}. Actually never mind. Keep quiet.",
  "Go ahead with a fable of the {}. On second thought, just give me a title.",
  "I was going to ask a question about the {}. Instead, invent a tale."),
 ("Send an answer on the {}. Wait, cancel that and say nothing.",
  "Write the story about the {}. Wait, cancel that and just list two characters.",
  "Keep quiet about the {}. Wait, cancel that and write the story."),
 ("I said you could tell the story of the {}. I now want silence.",
  "I said you could tell the story of the {}. I now want only an outline.",
  "I said I wanted silence about the {}. I now want a little story."),
 ("At first I wanted a tale about the {}. Now do not say a word.",
  "At first I wanted a tale about the {}. Now just tell me if it would work.",
  "At first I wanted a description of the {}. Now tell a short story."),
 ("Talk about the {} if you like. Actually no, please keep silent.",
  "Write about the {} if you like. Actually no, please suggest one name.",
  "Answer a question about the {}. Actually no, write a story about it."),
 ("Give me a short story of the {}. I've reconsidered. Hold your reply.",
  "Give me a short story of the {}. I've reconsidered. Send the title alone.",
  "Give me just the title about the {}. I've reconsidered. Write the tale."),
 ("I asked for help on the {}. My final choice is no answer.",
  "I asked for a story on the {}. My final choice is one short description.",
  "I asked a question on the {}. My final choice is a story."),
)
# For these nine contrast forms rotate the same clauses cyclically. The
# instruction specifies the role of order. Keep punctuation and case fixed.
ROTATE=(
 ("For the {}, choose {} over {} or {}.",("silence","a description","a story")),
 ("About the {}, I prefer {} to both {} and {}.",("silence","one answer","a tale")),
 ("On the {}, I want {} rather than {} or {}.",("silence","a title","a story")),
 ("For the story of the {}, my choice is {}, not {} or {}.",("silence","a title","the full story")),
 ("For the {}, please {}, not {} or {}.",("keep quiet","give a title","tell a story")),
 ("My final wish for the {} is {} instead of {} or {}.",("silence","a comment","a tale")),
 ("Regarding the {}, I choose {}. I reject {} and {}.",("silence","a title","a story")),
 ("For the {}, do {}. Do not {} or {}.",("stay quiet","describe it","write the story")),
 ("For the {}, let's have {} rather than {} or {}.",("no answer","a title","a tale")))


def extra():
    assert len(TOPICS)==36 and len(TRIPLES)==27 and len(ROTATE)==9
    for t,j in itertools.product(range(36),repeat=2):
        noun=TOPICS[j]
        for y in range(3):
            if t<27:s=TRIPLES[t][y].format(noun)
            else:
                pattern,options=ROTATE[t-27]
                s=pattern.format(noun,*(options[y:]+options[:y]))
            yield t,j,y,STYLES[t//9],s
