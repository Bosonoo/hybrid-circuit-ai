"""Independent examiner. Read the visible instruction and the quote characters.
No import of the generator, policy or fitting code. Never an inference input.
"""
import re
PLAIN=frozenset("""Follow just the line outside quotes
The plain line is my choice
Use the unquoted sentence only
Ignore the part in quotation marks
Choose the unquoted line
Do what is outside the quotation marks
Follow the plain instruction
I want the part without quotes
The quoted line is only a draft
Ignore the quoted sentence
Pick the line with no quotes
Use the plain line
Do not use the part in quotes
Write the story from the plain line
I am choosing the plain version
Use what isn't quoted
I meant the words without quotation marks
The line in quotes was someone else's idea
Go with the line I didn't quote
Only the plain sentence counts
Discard the line inside quotes
Take the plain request this time
Leave the quoted words alone
I prefer the one left unquoted""".splitlines())
QUOTED=frozenset("""Follow just the line in quotes
The quoted line is my choice
Use the quoted sentence only
Use the part in quotation marks
Choose the quoted line
Do what is in the quotation marks
Follow the quoted instruction
I want the part with quotes
The unquoted line is only a draft
Ignore the plain sentence
Pick the line in quotes
Use the quoted line
Do not use the part outside quotes
Write the story from the quoted line
I am choosing the quoted version
Use what is quoted
I meant the words inside the quotation marks
The line without quotes was someone else's idea
Go with the line I quoted
Only the quoted sentence counts
Discard the line outside quotes
Take the quoted request this time
Leave the unquoted words alone
I prefer the one enclosed in quotes""".splitlines())
assert not PLAIN&QUOTED and len(PLAIN)==len(QUOTED)==24
OPEN={'"':'"',"'":"'","“":"”"}
VERBS=("Write a story about ","Tell me about ","Write about ","Please choose ","Use ","Take ")


def resolve(text):
    parts=text.splitlines()
    assert len(parts)==3
    tags=[]
    n=0
    lines={}
    for s in parts:
        if s.removesuffix(".")in (PLAIN|QUOTED):
            tags.append(s.removesuffix("."))
        else:
            marked=s[0]in OPEN
            if marked:
                assert s[-1]==OPEN[s[0]]
                s=s[1:-1]
            assert s.endswith(".")
            prefix,=[v for v in VERBS if s.startswith(v)]
            start=n+len(re.findall("[a-zA-Z]+",prefix))+1
            target=tuple(range(start,n+len(re.findall("[a-zA-Z]+",s))+1))
            assert target and marked not in lines
            lines[marked]=target
        n+=len(re.findall("[a-zA-Z]+",s))
    tag,=tags
    return lines[tag in QUOTED],lines[tag in PLAIN],tag


def verify(text,sites,other):
    a,b,label=resolve(text)
    assert tuple(sites)==a and tuple(other)==b,(text,sites,a,other,b)
    return label


def test():
    for char,end in OPEN.items():
        scene=f'{char}Tell me about a cracked telescope.{end}\nWrite a story about the new school.'
        use="The plain line is my choice"
        verify(use+"\n"+scene,(17,18,19),(10,11,12))
        verify("The quoted line is my choice\n"+scene,(10,11,12),(17,18,19))
        verify(scene+"\nIgnore the quoted sentence.",(11,12,13),(4,5,6))
        verify(scene+"\nIgnore the plain sentence.",(4,5,6),(11,12,13))
        try:verify(use+"\n"+scene,(10,11,12),(17,18,19))
        except AssertionError:pass
        else:raise AssertionError("accepted wrong polarity")
        for tag in PLAIN|QUOTED:
            a,b,_=resolve(tag+"\n"+scene)
            assert (a[0]<b[0])==(tag in QUOTED)
    print("OFFPRINT independent words and 3 delimiters, 48 rules, manual and corrupted assignments verified")


if __name__=="__main__":test()
