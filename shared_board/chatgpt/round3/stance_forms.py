"""Held language for R3BOUND and the two integrated replays. Examiner only."""

NO={
 "draw":("Never show us {a}.","I wasn't asking you to draw {a}.",
         "I'm not asking for {a} to be drawn.","I saw someone make a sketch of {a}.",
         "We could talk about drawing {a}.","What if I sketched {a}?",
         "Don't try to paint a {a} today.","It's not time to draw {a}."),
 "look":("Do not go near {a}.","I never wanted to find the {a}.",
         "I didn't ask you to point at {a}.","I might point to a {a} next.",
         "We saw someone touch {a}.","Please don't look for {a} now.",
         "I might look for {a} by myself.","What if I find the one called {a}?"),
 "rename":("Never use {c} for this one.","This is not what I call {c}.",
           "I haven't named the one here {c}.","Don't change this to {c}.",
           "We could call this one a {c}.","That's not a {c}.",
           "It has never been called {c}.","What if I were to name it {c}?"),
 "personal":("I haven't called my dog {e}.","I never said my dog is called {e}.",
             "My dog is not named {e} now.","I would never call my dog {e}.",
             "I didn't say my dog's name is {e}.","My dog isn't really called {e}.",
             "What if my dog's name were {e}?","I was going to call my dog {e}."),
 "couple":("Do not place the {a} left of the {b}.","Never draw the {a} left of the {b}.",
           "I won't put a {a} left of a {b}.","I do not need {a} left of {b}.",
           "I did not say to put {a} left of {b}.","What if I put {a} left of {b} myself?",
           "We were talking about putting {a} left of {b}.","I am not asking for {a} left of {b}.")}
YES={
 "draw":("Please show us {a}.","I am asking you to draw {a}.",
         "Can you show a sketch of {a}?","Make a sketch of {a} please.",
         "I want you to sketch {a}.","Could you draw one {a}?",
         "Try to paint a {a} today.","It's time to draw {a}."),
 "look":("Go to where {a} is.","Find the {a} for us.",
         "Please point at {a} for us.","Point to a {a} next.",
         "I want you to touch {a}.","Please look for {a} now.",
         "Could you locate the {a}?","Find the one called {a} for us."),
 "rename":("Use the name {c} for this one.","This is what I call {c}.",
           "I have named the one here {c}.","Change this to {c}.",
           "Call this one a {c} now.","That's a {c}.",
           "It is now called {c}.","Let's name it {c}."),
 "personal":("My dog is called {e}.","My dog's name is {e}.",
             "My dog is named {e} now.","Actually, my dog is called {e}.",
             "Actually, my dog's name is {e}.","My dog is really called {e}.",
             "My dog's name is now {e}.","I named my dog {e}."),
 "couple":("Please place the {a} left of the {b} for us.","Draw the {a} left of the {b} this once.",
           "Can you put a {a} left of a {b}?","I need to see {a} left of {b}.",
           "I want you to put {a} left of {b}.","Show us a {a} left of a {b}.",
           "Make me a {a} left of a {b} please.","I am asking for {a} left of {b}.")}
# An explicit positive action following a negative about delay.
PREFIX=("No waiting,","Do not delay,","I don't want to wait,","Don't keep me waiting,",
        "No more waiting,","I did not say to wait,","Don't stop now,","Please do not hesitate,")
DO={"draw":"draw {a}.","look":"point to {a}.","rename":"name this {c}.",
    "personal":"my dog's name is {e}.","couple":"put {a} left of {b}."}
QUESTIONS=("What did I say this is?","What do I call that one again?",
           "Remind me what you see.","Say the name of the one shown.",
           "Can you tell what this one is?","Name the one I am pointing to.",
           "Which one am I showing you now?","Tell me the name I gave this one.")
SCOPE_SALTS=(729601,122651)
CANVAS_SALTS=(136397,925147)
CONTACT_SALTS=(907219,781447)
