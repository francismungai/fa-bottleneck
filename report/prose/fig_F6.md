Measured (T5): BP is flat with depth (MNIST 98.03-98.16 %, Fashion-MNIST 88.53-88.66 % from L = 2 to 12), so
the plain tanh networks used here remain trainable by BP at depth 12 and depth utility is meaningful. FA
degrades steadily with depth: its gap to BP grows from 0.83 to 3.00 points on MNIST and from 0.50 to 2.84 on
Fashion-MNIST between L = 2 and 12. DFA degrades much less (gap 0.64 -> 1.46 and 0.36 -> 0.64). Frozen loses
accuracy with depth as well (MNIST 91.77 -> 87.01 %), so the benefit of training the hidden layers (depth
utility, accuracy minus Frozen) actually grows with depth for both rules, to 8.02 (FA) and 9.56 (DFA) points
on MNIST at L = 12. Interpretation: in this range of depths random feedback never becomes useless; DFA is the
more depth-robust rule in accuracy, even though its alignment at L = 12 is low on MNIST (F7).
