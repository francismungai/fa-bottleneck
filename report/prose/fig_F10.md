Measured (T8, eight seeds per point; T1, five seeds): in the left panel, where hidden layer 3 keeps all 256
units but only m of them can learn, both lines are flat. FA's gap to equally masked BP is 1.07, 1.16, 1.11 and
1.11 points at m = 256, 64, 16 and 4; DFA's is 0.79, 0.84, 0.72 and 0.75, and every interval overlaps the
others. Masked BP itself stays at 98.0-98.1 %. In the right panel, where the layer is physically narrowed to
k units, the same gaps start at about the same level (FA 1.08, DFA 0.78 at k = 256) but rise to 1.67 and 5.00
at k = 4 and to 6.15 and 12.28 at k = 2. Interpretation: under these conditions (MNIST, tanh, 256-unit
layers, 30 epochs), letting only four units of a layer learn costs FA and DFA nothing measurable as long as
all 256 units still carry the signal forward; narrowing the layer to four units does. The failure follows the
loss of information flow, not the loss of weights that can align (H5, section 6). Two caveats: with m = 4 the
other 252 units still pass rich random features forward, which a physical 4-unit layer cannot; and the
learning rate was chosen separately for each m (T8), as for every configuration.
