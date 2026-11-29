Measured (T7, S3, S4): autoencoder test MSE against k, with two references that need no training of the
hidden layers: PCA (the best linear autoencoder) and the least-squares optimum of the Frozen decoder (the best
error a network with untrained hidden layers could reach). BP beats PCA for k <= 64 on both datasets and loses
to it at k = 128 and 256 within 30 epochs. FA is worse than BP at every width and worse than
PCA at every width (e.g. MNIST k = 32: BP 0.1205, FA 0.2615, PCA 0.1775). DFA is worse than FA at most widths
and worse than the Frozen optimum at k = 4-32 on MNIST and k = 8-64 on Fashion-MNIST (e.g. Fashion-MNIST
k = 32: DFA 0.2160, Frozen optimum 0.1947). FA beats the Frozen optimum at every width except MNIST k = 2 and
Fashion-MNIST k = 4, where the two are within 0.002. The SGD-trained Frozen baseline (grey dotted line) sits above its own optimum at middle widths because
SGD does not converge on those features in 30 epochs (section 8, D-35). Interpretation: for reconstruction,
random feedback is much further from BP than for classification at the same widths, and DFA's hidden-layer
training is, at middle widths, no better than leaving those layers random.
