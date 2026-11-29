Measured (T6): final gradient cosine against layer position, one line per depth. The two rules have opposite
shapes. FA is best aligned in the last hidden layer (0.48-0.80) and worst in the middle of deep networks; alignment
generally falls as depth grows (MNIST layer 1: 0.52 at L = 2, 0.27 at L = 12). DFA is roughly flat or
decreasing from the input side and, for L >= 4, is worst in the last hidden layer, which reaches 0.09 (Fashion-MNIST, L = 8)
and 0.00 (MNIST, L = 12). On MNIST the whole DFA profile drops from about 0.55-0.68 at L <= 8 to about 0.2-0.35
at L = 12, while on Fashion-MNIST DFA's first layers stay at 0.67-0.85 at every depth. Interpretation: the
last hidden layer receives the same kind of signal under both rules (the output error through one fixed random
matrix), so the large difference there must come from how the forward weights above it evolve, which depends
on how the rest of the network learns. The low DFA alignment at MNIST L = 12 coexists with only a 1.46-point
accuracy gap (T5), a reminder that gradient cosine and accuracy can disagree.
