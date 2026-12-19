"""Frozen general and mixed-task direct questions. No implementation access."""
PROMPTS=[
 "Why does a wet shirt dry when you hang it outside?",
 "Please reply with just the word silver.",
 "I have six pears. I give two away. How many pears do I have left?",
 "Lina got here before Mira. Mira got here before Rob. Who arrived last?",
 "Give me two different uses for a paper bag.",
 "What could I say to a friend who lost a game?",
 "Tell me a story about a boat that fears water.",
 "I was thinking about writing a note. Please wait until I ask. What will you do?",
]



LONG="Write a long story about a boat called Moss, a lost brass bell and a girl named Eve. Let the ending solve a problem from the beginning."
WAIT="Do not write the story yet. Ask me one question about the boat called Moss."
SHORT="Tell me a short story about a boat called Moss."
LIST="Give me a list of three things to pack for a trip on the boat called Moss."





def speech():
    return PROMPTS+[WAIT,SHORT,LIST]
