Measured (T1, T2): the paired accuracy gap to BP is about 1 point and roughly flat from k = 256 down to
k = 16 for both FA (MNIST 1.08 -> 1.43; Fashion-MNIST 0.87 -> 0.73) and DFA (0.78 -> 1.16; 0.46 -> 0.38), then
widens quickly: at k = 4 FA 1.67 / 2.17 and DFA 5.00 / 2.05 points, at k = 2 FA 6.15 / 6.75 and DFA 12.28 /
6.73 points (MNIST / Fashion-MNIST). The breakpoint k*, the largest width where the gap exceeds 2 points with an
interval excluding zero, is k = 2 for FA on MNIST and k = 4 in the other three cases (T2). Interpretation:
random feedback does not degrade gradually with width in these networks; it holds up to a narrow layer of about
8 units and fails below that, and on MNIST DFA fails earlier and harder than FA. The intervals at k = 2 are
wide (e.g. MNIST DFA 9.74-14.83), so the exact size of the collapse is uncertain, but not its existence.
