# Language experiment: report

Written by `lang/run_all.py` on 2026-12-03 at 21:19 from the result files. Do not edit it by hand: `run_all.py --status` rewrites it.

Scores are bits per character on held-out text. Lower is better.

## Where it stands

- `dryrun`: done
- `pilot_circuit`: done
- `pilot_ceiling`: done
- `pilot_ceiling_b`: done
- `dryrun_main`: done
- `main_circuit_s42`: done
- `main_ceiling_s42`: done
- `main_circuit_s43`: done
- `main_ceiling_s43`: done
- `main_circuit_s44`: done
- `main_ceiling_s44`: done

11 of 11 stages are done.

## Results against the pass marks

| Run | Nodes | Links | Floor | Circuit | Ceiling | Gap closed | 1. Beats the floor | 2. Closes half the gap | 3. Step check |
|---|---|---|---|---|---|---|---|---|---|
| pilot | 2,048 | 8,130,496 | 3.334 | 1.381 | 1.579 | 111.3% | yes | yes | yes |
| main seed 42 | 4,096 | 33,038,272 | 3.334 | 1.283 | 2.027 | 156.9% | yes | yes | yes |
| main seed 43 | 4,096 | 33,038,272 | 3.334 | 1.290 | 2.047 | 158.8% | yes | yes | yes |
| main seed 44 | 4,096 | 33,038,272 | 3.334 | 1.298 | 2.048 | 158.2% | yes | yes | yes |

**4. Marks 1 to 3 hold on all 3 main seeds:** yes

"Gap closed" is (floor - circuit) / (floor - ceiling). The step check compares the score at the finest step the circuit trained on with the score at half that step, which it never trained on; the change may be at most 10% of what the circuit gained over the floor.

## Step check in detail

| Run | Steps per character: score | Change at the untrained step | Allowed |
|---|---|---|---|
| pilot | 2: 1.419, 4: 1.381, 8: 1.522 | 0.141 | 0.195 |
| main seed 42 | 2: 1.311, 4: 1.283, 8: 1.377 | 0.094 | 0.205 |
| main seed 43 | 2: 1.322, 4: 1.290, 8: 1.378 | 0.088 | 0.204 |
| main seed 44 | 2: 1.331, 4: 1.298, 8: 1.401 | 0.103 | 0.204 |

## After each pass over the text

| Run | Model | Held-out score after each pass | Training minutes |
|---|---|---|---|
| pilot | circuit | 1.502, 1.410, 1.381 | 25.2 |
| pilot | ceiling (GRU, 1,604 hidden, learning rate 0.002) | 3.464, 1.684, 1.579 | 1.5 |
| main seed 42 | circuit | 1.412, 1.315, 1.283 | 63.1 |
| main seed 42 | ceiling (GRU, 3,276 hidden, learning rate 0.002) | 2.457, 2.115, 2.027 | 5.4 |
| main seed 43 | circuit | 1.416, 1.319, 1.290 | 63.8 |
| main seed 43 | ceiling (GRU, 3,276 hidden, learning rate 0.002) | 2.386, 2.068, 2.047 | 5.2 |
| main seed 44 | circuit | 1.432, 1.330, 1.298 | 63.9 |
| main seed 44 | ceiling (GRU, 3,276 hidden, learning rate 0.002) | 2.451, 2.101, 2.048 | 5.4 |

## Speed and memory of the circuit runs

| Stage | Characters per second | GPU memory used | GPU memory free at start |
|---|---|---|---|
| `dryrun` | 33,793 | 3.1 GB | 14.7 GB |
| `pilot_circuit` | 36,556 | 3.1 GB | 14.7 GB |
| `dryrun_main` | 13,024 | 6.7 GB | 14.7 GB |
| `main_circuit_s42` | 14,620 | 6.7 GB | 14.7 GB |
| `main_circuit_s43` | 14,469 | 6.7 GB | 14.7 GB |
| `main_circuit_s44` | 14,435 | 6.7 GB | 14.7 GB |

## What the models wrote

Each was given "Once upon a time" and wrote 300 characters. Unedited.

**pilot, circuit:**

~~~
Once upon a time come home. "Where dad will me!" Lily said.
At the bus in the stars - he was about.
The sun said goodbye and fell to the pond. They both did not feel the tree and ran to the puppy. They sat down the store. They see a big ball and could help her. They were happy and a cake and felt the treat, but the
~~~

**pilot, ceiling:**

~~~
Once upon a time they had don. When they went out, Mom nodded and was being happily saw some fish touch them in inparse flowers and thought family about the old made the tree and requestled a big crack. He hopped and walked too flying. She started to letter that he was so two lovely and decided to covered it from t
~~~

**main seed 42, circuit:**

~~~
Once upon a time with her dreams on a thind and soon.
Lila and Tom are happy to see the sun before.
<|endoftext|>

Once upon a time there was a little girl named Lily. She loved to play with it all day. They were both very much for the stars and watch her lots of fun. They were very happy. They played together and 
~~~

**main seed 42, ceiling:**

~~~
Once upon a time could said, "She love him and cally. You reating for. Sug dom said. "You's mom's they was make she was sai," Tom at the soung. She loved the smiled and Max closer. But it day on a back. He had and said, "I don's name he taky want to he yould said, "I want. They ad at the each way the old the fix to
~~~

**main seed 43, circuit:**

~~~
Once upon a time. Anna thanked her toy balloons and splashed the roof. They go. The dog is a bit of noise. They want to buy a cake named Tim.
He wished she had so much mailing to their toys. They thought they were back on his jar. Brown comes and singing that such a gift in the sun.
<|endoftext|>
Once upon a time, 
~~~

**main seed 43, ceiling:**

~~~
Once upon a time, they they went to pot clost said a put to stoptes, and Lily saw other was to to be and day, an Ben you name a be named Lily's friends and the on the small to the the can bugh and alon. They want to go on he was a broat could someting and saw a but the with and said, buttek bearning the man becked 
~~~

**main seed 44, circuit:**

~~~
Once upon a time he was not a few so lonely. It was how to put it back to something new. She thought it was so big and he was surprised.
But then, the plane didn't listen to his friend again. She saw a great classroon, when she saw a big hole in the garden. She was brave and they were doing and proud. 
"Stops, plea
~~~

**main seed 44, ceiling:**

~~~
Once upon a time hew the could, she hlade was to saw this was thee help.
"Wook on him.
Mommy that huging of the pally the sky. The bandgay other some and huggs gon the couds."
The to the unttles the was so enjoying got to mocket was very happy to have to they thank. They witht happy and Lily specight be Saras a mig
~~~

## Settings and files

- Text: `TinyStories-valid.txt`, 19,447,282 bytes
- Scale `full`: pilot 2,048 nodes, main 4,096 nodes, passes over the text: 3, seeds [42, 43, 44]
- PyTorch 2.14.1+cu130 on NVIDIA GeForce RTX 4080 SUPER
- Code fingerprints (first 16 characters of each file's SHA-256):
  - `lang/chars.py`: `2f398dfef530b5b8`
  - `lang/circuit_lm.py`: `c3b0870d6d06fde5`
  - `lang/train.py`: `963e81767b0410d6`
  - `lang/baselines.py`: `659720d86f7f4c81`
  - `lang/run_all.py`: `903ba67e098ee037`
  - `model/gpu_circuit.py`: `716d31b9ea43c3a4`
  - `model/circuit.py`: `3c27a1ce2dd34e26`
