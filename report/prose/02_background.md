*Citations marked [not re-checked] were not verified against the paper during Phase 3 (the publisher's page
could not be read); check them before citing.*

**Neurons and networks.** A biological neuron collects signals from thousands of others through synapses of
different strengths and fires when its combined input is large enough. Artificial neural networks keep only
this skeleton: each unit computes a weighted sum of its inputs and passes it through a fixed nonlinear
function. The perceptron (Rosenblatt, 1958) [not re-checked] was an early learning model of this kind with a
single layer of adjustable weights. Networks with several layers ("hidden" layers between input and output)
can represent far more, but raise the question of how to adjust the weights of units deep inside the network:
the credit assignment problem.

**Backpropagation.** Backpropagation (BP; Rumelhart, Hinton and Williams, 1986) [not re-checked] solves credit
assignment exactly for a differentiable network. It compares the output with the target, then sends that error
backward layer by layer, multiplying at each step by the transpose of the forward weight matrix. Each layer then
moves its weights in the direction that most reduces the error. BP is how almost all modern networks are
trained.

**The weight transport problem.** For the backward pass, BP needs every backward connection to carry exactly
the strength of the forward connection it mirrors. Real neurons are not known to share their synaptic strengths
with separate backward pathways in this way, which is one reason BP has long been considered biologically
implausible (Crick, 1989 [not re-checked]; Lillicrap et al., 2020 [not re-checked]). Launay et al. (2019)
describe the problem as one that "forbids the feedback weights from sharing information with the feedforward
ones".

**Feedback alignment (FA).** Lillicrap et al. (2016) [not re-checked] proposed replacing the transposed forward
weights on the backward path with fixed random matrices. The resulting updates start out unrelated to the true
gradient, but the forward weights come to align with the random feedback during training, after which the
updates point roughly in a useful direction. Refinetti et al. (2021) analysed this as two phases, "an alignment
phase" followed by "a memorisation phase", and showed that in deep networks it proceeds "sequentially from the
bottom layers of the network to the top".

**Direct feedback alignment (DFA).** Nøkland (2016) proposed sending the error "through fixed random feedback
connections directly from the output layer to each hidden layer", instead of layer by layer. Each layer then
depends only on the output error and its own random matrix, which removes the backward chain through other
layers. Nøkland reported that this trains convolutional and "very deep networks". DFA has since been applied
to large modern architectures such as Transformers, but "notoriously fails to train convolutional networks"
(Refinetti et al., 2021).

**Known limits: narrow layers and depth.** Random feedback is known to work well on small tasks such as MNIST
and to fall behind BP on harder ones: on CIFAR and ImageNet, FA variants "perform significantly worse than BP"
(Bartunov et al., 2018). Two limits are directly relevant here.
- *Narrow layers.* Hinton (2022) remarked in a footnote that random feedback "is particularly bad at squeezing
  information through narrow bottlenecks", without an experiment. Lansdell et al. (2019) found that in a
  784-200-2-200-784 MNIST autoencoder, "feedback alignment performs poorly" and "does not learn to separate
  digits in the bottleneck layer at all". Launay et al. (2019) named a "bottleneck effect that prevents
  alignment in narrow layers" for DFA: in a three-layer, 800-unit network on CIFAR-10 they let only some units
  of the second layer receive updates, and accuracy and alignment rose with the number of trainable units up
  to "around 100 neurons", then levelled off. They proposed that convolutions fail under DFA because they
  create such bottlenecks.
- *Depth.* Hao et al. (2026) report that in residual MLPs on CIFAR-10, FA's gradient cosine in the deep layers
  falls from 0.96 with 2 blocks to 0.09 with 12, while DFA's deep-block cosine stays near zero at all depths.
  They recommend reporting cosine per layer rather than averaged, checking that the BP reference gradient is not
  numerically zero, and comparing against a network whose hidden blocks are frozen.

**What this study adds.** Each limit has been reported in one setting, for one rule, with one manipulation.
This study maps them under identical conditions: a physically narrowed layer at eight widths, plain networks at
five depths, FA and DFA side by side, alignment measured in every layer, a frozen-hidden-layer control, and
Launay et al.'s unit-mask manipulation repeated (ablation 4a) to ask whether narrow layers fail because they
carry less information or because they have too few weights to align.
