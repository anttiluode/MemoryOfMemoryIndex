# MemoryOfMemoryIndex

**Status: written and tested only on a random tiny model (the plumbing). It has not run on Qwen yet. There are no
results here yet.**

```
python3.13 -m pip install -r requirements.txt
python3.13 pathdep.py
```

One command. It downloads Qwen3-1.7B the first time (the same pinned checkpoint as the motor-circuit and taxonomy
repos), reads 7,965 words once (cached), and then runs everything below. On an RTX 3060 it should take minutes,
not hours, but that is a guess until it has run. `--quick` is a smaller version to see that it runs. `--tiny`
runs a random tiny model with no download (meaningless numbers, plumbing only).

## The question

LooseQualia walks through Qwen's concept space. A word list read off a spot (J-space, the nearest words) is a
low-resolution view of it, and what the model finally does with it is the high-resolution version. But that
picture mixes two different gaps:

1. **Projection.** A handful of decoded words is a few directions out of 2048. Very many vectors give the same
   words. "Same concepts, different output" can just mean moving inside that set.
2. **Memory.** In a transformer the state is not the current vector. It is the whole cache: every earlier
   position at every layer, which later layers look back into. At block 8 the current vector does not decide even
   the next token. So the earlier walk *can* matter, through attention.

In LooseQualia the painter sees `a photograph of <spot>`: one spot, one slot, a fixed seed. The picture is a
function of the spot alone, so gap 2 is zero there by construction. Yesterday's repetitive trips are gap 1
backwards: most directions of the 2560-dimensional space barely change what FLUX paints. A crude pixel count over
the 184 step-by-step paintings in LooseQualia3's `runs/20261217-140108` found half of all visual change in 10% of
the steps, and a change of nearest word did not predict a bigger change of picture (pixels, not SigLIP: a rough
measure).

So here the walk is let into the computation. The last k spots (k = 6) are written after block 8 into k slots:

```
Path: _ _ _ _ _ _

What is the last item on the path? / What is the path about? / What comes next on the path?
Answer:
```

Blocks 9 to 27 can now look from the last spot back to the earlier ones. Whether they do is measured, not assumed.

## What it measures

The answer change is the Jensen-Shannon divergence between two answer distributions (nats, 0 to 0.69). Every
effect is given next to a reference in the same units.

| step | question | reference |
| --- | --- | --- |
| **gate** | Is the walk read at all? Is the last word named, written as states vs as text? | all slots blank |
| **noise** | The same walks in batches of another size | must be far below everything else |
| **history** | Same last spot, 12 different earlier walks (each leading into it) | stepping the last spot to a neighbouring word; to a far word; earlier slots blank |
| **order** | The same earlier words reversed or shuffled | other earlier words |
| **lag** | Replace one earlier slot with a far word: effect by how far back it is | replacing the last spot |
| **predict** | Held-out journeys (their last word never seen in training) | see below |
| **latent** | Does distance in the space predict distance in the answers? | 0.25 for "big move, small change" if unrelated |

**predict** is ChatGPT's A/B/C/D, on 4,000 journeys that stand between words (like LooseQualia's in-between
pictures), so a spot's label is not the whole spot:

* **A**: the last spot's decoded label (its nearest word)
* **B**: the last spot's full vector
* **C**: B and the last move
* **D**: the whole walk
* **D, history swapped**: D trained normally, tested with another journey's earlier walk. If this is no worse than
  D, D is not using the history.
* the nearest training journey's answer (by B, by D), and the training mean.

Linear ridge regression on the final hidden state, scored in answer space (JS on the held-out journeys).

How to read it:

* **B much better than A**: the labels throw away what the model uses (gap 1).
* **D better than B, and D-swapped worse than D**: the history holds what the current vector does not (gap 2).
* **history / neighbour ratio**: how much where you came from matters, measured against where you are.
  For "last item" it should be small. For "about" and "next" it is the open question.
* **lag curve**: how long the walk is remembered, and whether the first or the latest steps weigh most.
* nothing above the references: in this frame the current spot is enough, and the index can be a map of spots.

## Files

`pathdep.py` the experiment, `lm.py` the frozen Qwen and the k-slot frame, `space.py` the landscape and the
walks, `measure.py` divergences and predictors, `test_pathdep.py` plumbing tests (`python -m unittest
test_pathdep`), `data/words.json` the 7,965 WordNet nouns from LooseQualia3.

Each run writes `runs/<time>/`: `results.json` (everything, with 95% bootstrap intervals over endpoints),
`report.txt` (the main lines in words), `pathdep.png`, and `episodes.npz` (the 4,000 journeys and their answers:
the first memories for the index).

Options: `--model Qwen/Qwen3-4B --revision none` (the encoder FLUX.2 klein uses, as in LooseQualia3),
`--k`, `--endpoints`, `--histories`, `--journeys`, `--questions end,about,next`, `--only history,lag`,
`--dtype bfloat16` (float32 is the default so that numerics stay far below the effects).

## After this

If history matters, the index has to remember journeys, not places. Either way, next:

2. **Where moving changes the experience.** With LooseQualia's painter: J = how the painting's SigLIP embedding
   changes as the spot moves, G = JᵀJ. A trip's length in experience is ∫√(ẋᵀ G ẋ) dt, where x is the spot along
   the trip. The in-between pictures give G by finite differences. A learned G(p) is the index in compact form: not
   what was seen, but where moving changes what is seen.
3. **Steps of equal experience.** Choose each step so the painting changes by a fixed amount: long strides through
   dead regions, small ones through the bursts. With the walk in k slots, paintings of a journey whose order
   matters.

Background: the GCML paper (Nature Machine Intelligence 2026, forward/inverse models and imagination on a learned
map), Coconut (continuous thoughts fed back as inputs), and "Observable Patterns Are Not Explanations" (EMNLP 2026:
judge by held-out prediction against controls, not by how trajectories look).

MIT licence. Qwen3 is Apache 2.0.
