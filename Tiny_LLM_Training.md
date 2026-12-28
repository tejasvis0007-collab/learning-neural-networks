# Day 3 --- Neural Networks: From a Tiny Language Model to Training Experiments

## What this walkthrough is about

Today's notebook continues building a character-level language model in
PyTorch. The goal is to teach a small neural network to predict the next
character in a name from the previous three characters.

The notebook moves from constructing the network, to training it with
backpropagation and gradient descent, to checking how well it
generalizes, and finally to experimenting with model capacity.

By the end, you should be able to explain: - how character embeddings
become the network's input; - what the weight matrices and bias vectors
do; - how the forward pass produces logits and a loss; - how
`backward()` calculates gradients and gradient descent updates
parameters; - why we use mini-batches and train/dev/test splits; - how
to reason about learning rate, underfitting, and model size; - how the
learned character embeddings can be visualized and used to generate
names.

------------------------------------------------------------------------

## 1. Build the character dataset

The notebook starts by loading a list of names and creating a vocabulary
of characters.

It builds two mappings: - `stoi`: character → integer index; - `itos`:
integer index → character.

The period `.` is assigned index `0`. It acts as a special boundary
character.

### Context and target

The model uses a `block_size` of 3. This means it looks at the previous
three characters to predict the next character.

For each name, the notebook: 1. starts with a context of three boundary
tokens: `[0, 0, 0]`; 2. takes the next character as the target; 3. adds
the current context to `X` and the target character index to `Y`; 4.
shifts the context forward by one character.

So: - `X` contains the previous-three-character contexts; - `Y` contains
the character each context should predict.

**Key idea:** this turns a list of names into many supervised learning
examples.

------------------------------------------------------------------------

## 2. Turn characters into embeddings

The notebook creates an embedding table:

``` python
C = torch.randn((27, 2))
```

There are 27 rows because there are 27 characters in the vocabulary.
Each row contains 2 learned numbers representing one character.

`C[X]` looks up the embedding vector for every character index in `X`.

The notebook also demonstrates one-hot encoding:

``` python
F.one_hot(torch.tensor(5), num_classes=27).float() @ C
```

This selects the same embedding as `C[5]`. The direct lookup `C[5]` is
simpler and is used for the rest of the notebook.

If the context contains 3 characters and each embedding has 2 numbers,
the combined input contains:

\[ 3 `\times 2`{=tex} = 6 `\text{ numbers}`{=tex} \]

That is why the first weight matrix starts with 6 input columns/rows in
its shape convention.

------------------------------------------------------------------------

## 3. Understand the network parameters

The notebook first experiments with a small hidden layer, then later
increases its size.

In the initial version:

``` python
W1 = torch.randn((6, 100))
b1 = torch.randn(100)

W2 = torch.randn((100, 27))
b2 = torch.randn(27)
```

What each parameter does:

  ------------------------------------------------------------------------
  Parameter                                    Shape Role
  --------------------- ---------------------------- ---------------------
  `C`                                      `(27, 2)` Embedding table: 27
                                                     characters, each
                                                     represented by 2
                                                     numbers

  `W1`                                    `(6, 100)` Connects the 6 input
                                                     values to 100 hidden
                                                     neurons

  `b1`                                      `(100,)` One bias for each of
                                                     the 100 hidden
                                                     neurons

  `W2`                                   `(100, 27)` Connects 100 hidden
                                                     neurons to 27 output
                                                     neurons

  `b2`                                       `(27,)` One bias for each of
                                                     the 27 output neurons
  ------------------------------------------------------------------------

The general shape rule is:

-   a weight matrix has shape
    `(number of values in previous layer, number of neurons in next layer)`;
-   a bias has one value for each neuron in the layer it belongs to.

The forward pass is:

``` python
emb = C[X[ix]]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Y[ix])
```

In words: 1. look up the embeddings for the mini-batch; 2. flatten the
three 2-dimensional embeddings into 6 input values; 3. calculate the
hidden layer and apply `tanh`; 4. calculate 27 output scores, called
logits; 5. compare those scores with the correct next characters using
cross-entropy loss.

The output has 27 logits because the model must score every possible
next character.

------------------------------------------------------------------------

## 4. Understand the loss

The notebook first constructs probabilities manually using
exponentiation and normalization, then uses the shorter PyTorch
function:

``` python
loss = F.cross_entropy(logits, Y)
```

Cross-entropy measures how well the model's predicted distribution
matches the correct target character. Lower loss means the model is
assigning better probability to the correct targets.

`logits` should be passed directly to `F.cross_entropy`; do not apply
softmax first. PyTorch handles the needed log-softmax calculation
internally.

------------------------------------------------------------------------

## 5. Count parameters and enable gradients

The notebook collects the learnable tensors:

``` python
parameters = [C, W1, b1, W2, b2]
```

It counts them with:

``` python
sum(p.nelement() for p in parameters)
```

Then it enables gradient tracking:

``` python
for p in parameters:
    p.requires_grad = True
```

This tells PyTorch to track operations involving these tensors so that
`loss.backward()` can calculate their gradients.

------------------------------------------------------------------------

## 6. Train with mini-batch gradient descent

The training loop repeatedly performs four stages.

### A. Build a mini-batch

``` python
ix = torch.randint(0, Xtr.shape[0], (32,))
```

This selects 32 random training examples.

### B. Forward pass

The model predicts the next characters and calculates the loss for this
mini-batch.

### C. Backward pass

``` python
for p in parameters:
    p.grad = None

loss.backward()
```

The gradients are reset, then backpropagation calculates how each
parameter contributed to the loss.

### D. Update the parameters

``` python
lr = 0.01
for p in parameters:
    p.data += -lr * p.grad
```

This is gradient descent. Each parameter is moved in the opposite
direction of its gradient.

The learning rate `lr` controls the size of each update: - too small:
learning can be very slow; - too large: updates can become unstable and
loss may jump around or increase; - a useful value: loss tends to
decrease efficiently without becoming unstable.

The notebook also introduces a possible learning-rate range test using
`torch.linspace` and `10**lre`. The idea is to try a range of learning
rates and record the loss, rather than guessing one value.

------------------------------------------------------------------------

## 7. Evaluate on training and development data

The notebook splits the examples into: - 80% training data; - 10%
development/validation data; - 10% test data.

The model learns from the training split. The development split helps
check whether it generalizes to examples it did not train on. The test
split is held back for a final evaluation.

The notebook calculates loss separately on `Xtr, Ytr` and `Xdev, Ydev`.

A useful first interpretation: - high training loss and similarly high
dev loss can indicate underfitting; - low training loss but noticeably
higher dev loss can indicate overfitting; - low and close training/dev
losses are generally a better sign.

Do not diagnose from the gap alone: consider the actual loss values and
whether the model has learned enough.

------------------------------------------------------------------------

## 8. Experiment with hidden-layer size

The notebook changes the hidden layer from 100 neurons to 300 neurons:

``` python
W1 = torch.randn((6, 300))
b1 = torch.randn(300)
W2 = torch.randn((300, 27))
b2 = torch.randn(27)
```

This increases the network's capacity and the number of parameters.

**Important observation:** adding more neurons does not guarantee that
loss will decrease. A larger network has more parameters to optimize,
and its result also depends on initialization, learning rate, training
duration, and the data. When comparing model sizes, keep the experiment
controlled: use the same data split, comparable training steps, and a
deliberate initialization/seed strategy.

The notebook then increases the embedding dimension from 2 to 10 and
changes the hidden layer to 200 neurons:

``` python
C = torch.randn((27, 10))
W1 = torch.randn((30, 200))
b1 = torch.randn(200)
W2 = torch.randn((200, 27))
b2 = torch.randn(27)
```

Why does `W1` now start with 30? There are 3 context characters, each
represented by 10 embedding values:

\[ 3 `\times 10`{=tex} = 30 \]

This experiment changes the representation size as well as the
hidden-layer size.

------------------------------------------------------------------------

## 9. Visualize the learned embeddings

The notebook plots the two-dimensional embedding table with one point
per character and labels each point with its character.

This lets you inspect how the model has arranged characters in its
learned embedding space.

For the 10-dimensional embedding experiment, the same direct 2D scatter
plot cannot display all dimensions at once. The earlier two-dimensional
visualization is specifically useful for the 2D embedding case.

------------------------------------------------------------------------

## 10. Generate names from the trained model

The final section samples new names from the model.

The generation process is: 1. initialize the context with three boundary
tokens; 2. look up the context embeddings; 3. run the forward pass to
get logits; 4. convert logits into probabilities with `softmax`; 5.
sample a character with `torch.multinomial`; 6. shift the context
forward and repeat; 7. stop when the model samples the boundary
character `.`.

The model is not retrieving names from the training list. It is sampling
one character at a time from the probability distribution it has
learned.

------------------------------------------------------------------------

## Important shapes to remember

For the initial 2-dimensional embedding and 100-neuron hidden layer:

  ------------------------------------------------------------------------
  Tensor                                       Shape Meaning
  --------------------- ---------------------------- ---------------------
  `Xtr[ix]`                                `(32, 3)` 32 examples, 3
                                                     context characters
                                                     each

  `C[Xtr[ix]]`                          `(32, 3, 2)` 2D embedding for each
                                                     context character

  `emb.view(-1, 6)`                        `(32, 6)` Three 2D embeddings
                                                     flattened into 6
                                                     values

  `h`                                    `(32, 100)` 100 hidden
                                                     activations for each
                                                     example

  `logits`                                `(32, 27)` 27 character scores
                                                     for each example
  ------------------------------------------------------------------------

For the 10-dimensional embedding and 200-neuron hidden-layer experiment:

  ------------------------------------------------------------------------
  Tensor                                       Shape Meaning
  --------------------- ---------------------------- ---------------------
  `C[Xtr[ix]]`                         `(32, 3, 10)` 3 character
                                                     embeddings, each with
                                                     10 values

  `emb.view(-1, 30)`                      `(32, 30)` Three 10D embeddings
                                                     flattened

  `h`                                    `(32, 200)` 200 hidden
                                                     activations per
                                                     example

  `logits`                                `(32, 27)` 27 output scores per
                                                     example
  ------------------------------------------------------------------------

------------------------------------------------------------------------

## Suggested way to study this notebook

1.  Trace one example through `X` and `Y`: identify the three-character
    context and its next-character target.
2.  Explain why `C` has 27 rows and why its second dimension is the
    embedding size.
3.  Work out the shapes of `emb`, `h`, and `logits` before running the
    cells.
4.  Explain what `W1`, `b1`, `W2`, and `b2` each connect or adjust.
5.  Follow one training iteration: mini-batch → forward pass → loss →
    gradients → parameter update.
6.  Compare training and development loss.
7.  Change one model setting at a time and record what happens.
8.  Run the sampling code and inspect the generated names.

## Questions to check your understanding

-   Why does a 3-character context with 2D embeddings become 6 input
    values?
-   Why does `b2` contain 27 values?
-   What information does `loss.backward()` calculate?
-   What changes when the learning rate increases?
-   Why doesn't increasing the number of hidden neurons guarantee lower
    loss?
-   Why do we evaluate on a development split that the model does not
    train on?
-   Why does generation stop when the model samples `.`?

**Main takeaway:** this notebook builds a complete small language model
pipeline: represent characters as embeddings, process them through a
neural network, train its parameters with backpropagation and gradient
descent, evaluate generalization, visualize embeddings, and generate new
character sequences.
