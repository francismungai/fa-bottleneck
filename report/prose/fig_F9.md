Measured (M9 reconstruction grids, seed 0): at k = 32 BP reconstructs every test digit and garment clearly; FA
keeps the overall shape with blurring and some wrong strokes; DFA is blurrier still; Frozen produces shapes
that are often of the wrong class. At k = 2, BP's reconstructions are blurred but recognisable class
prototypes (7, 1, 0, 9; shoe, trousers, shirt), whereas FA, DFA and Frozen produce nearly the same blurred
average image for every input. Interpretation: at k = 2, random feedback does not learn a 2-unit code that
separates the classes, in agreement with Lansdell et al. (2019) for FA on a 784-200-2-200-784 MNIST
autoencoder; the same holds here for DFA and on Fashion-MNIST. These are single-seed images; T7 gives the
numbers.
