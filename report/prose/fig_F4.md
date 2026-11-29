Measured (S1, from the probe records): gradient cosine over training for each layer at k = 256, 32 and 4.
Every rule starts near zero (random feedback is initially unrelated to the true gradient) and alignment rises
from roughly step 10-30 onward, as in the "align, then memorise" picture of feedback alignment. At k = 256 all
layers rise together to about 0.5-0.8 by the end. At k = 32 the bottleneck layer aligns first and highest
(about 0.85). At k = 4 the curves are noisy across seeds, the bottleneck layer still aligns, DFA's layers 1-2
level off near 0.3-0.4, and on MNIST FA's layer 4 turns negative within the first ~30 steps and stays below zero
for the whole run. Interpretation: the low final alignments at small k are not a late-training artefact of the
error shrinking to zero (one of the risks named in the spec); those layers never align in the first place.
