Measured (T1): with a wide bottleneck (k = 256) all three learning rules are within about 1 point of each other
(MNIST: BP 98.12 %, DFA 97.34 %, FA 97.04 %; Fashion-MNIST: 88.63, 88.17, 87.75 %), while Frozen is far below
(90.72 % and 82.68 %). As k shrinks, BP barely moves until k = 4 (MNIST 97.22 % at k = 4, 96.51 % at k = 2),
FA and DFA stay close to BP down to k = 8, and both drop sharply at k = 4 and k = 2 (MNIST k = 2: FA 90.35 %,
DFA 84.22 %; Fashion-MNIST k = 2: FA 78.31 %, DFA 78.34 %, BP 85.07 %). Frozen falls steadily with k (MNIST
21.72 % at k = 2), because an untrained narrow layer discards most of the input. Every method is shown with
its own tuned learning rate (T9).
