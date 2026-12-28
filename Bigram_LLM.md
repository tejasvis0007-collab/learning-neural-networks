# Day 2 --- Building a Bigram Character-Level Language Model

## Introduction

On Day 2, I moved from building the basic components of a neural network
to using a neural network to learn patterns in data.

The focus of this notebook is a **character-level language model**. I
use a dataset of names and teach a model to predict which character is
likely to come next. For example, after seeing the character `a`, the
model learns which characters commonly follow it.

This day helped me connect probability, tensors, neural networks, loss
functions, and gradient descent in one practical experiment.

## What I explored

### 1. Bigram language models

I started with the idea of a *bigram*: a pair of consecutive characters.
By counting how often each character is followed by another character, I
could build a simple statistical model of character transitions.

I also used special start and end markers (`.`) to represent where a
name begins and ends.

### 2. Representing character counts with PyTorch tensors

I created a 27 × 27 count matrix:

-   Each row represents the current character.
-   Each column represents the next character.
-   Each cell stores how often that character transition appears in the
    dataset.

I used PyTorch tensor operations to build and inspect this matrix, and
Matplotlib to visualize the character-transition counts.

### 3. From counts to probabilities

I converted the counts in each row into probabilities by dividing each
count by the row total. This gives a probability distribution for the
next character.

I also explored **model smoothing** by adding one to the counts before
normalization. This avoids assigning a zero probability to a character
transition that did not appear in the training data.

### 4. Sampling new names

Using `torch.multinomial`, I sampled the next character from a
probability distribution. Repeating this process until the end marker
produced complete names.

This made the language model tangible: it was not memorizing a list of
outputs, but generating sequences one character at a time using learned
probabilities.

### 5. Measuring model performance with likelihood and loss

I explored likelihood, log-likelihood, and negative log-likelihood
(NLL).

The central idea is to measure how much probability the model assigns to
the correct next character:

-   Higher probability for the correct character means a better
    prediction.
-   Taking the logarithm makes probabilities easier to combine.
-   Negative log-likelihood turns this into a quantity we want to
    minimize.

I also built input (`xs`) and target (`ys`) examples from consecutive
characters in the names dataset.

### 6. Replacing the count table with a neural network

Next, I introduced a trainable weight matrix, `W`.

I used **one-hot encoding** to represent each input character as a
vector. Multiplying this vector by `W` produces scores (logits) for the
possible next characters.

I then used exponentiation and normalization to convert those scores
into probabilities. Together, these operations are the **softmax**
operation.

### 7. Training with gradient descent

Finally, I trained the weight matrix using the following process:

1.  Forward pass: calculate logits and probabilities.
2.  Loss calculation: measure the negative log-likelihood of the correct
    next characters.
3.  Gradient reset: clear the previous gradients.
4.  Backward pass: use `loss.backward()` to calculate gradients.
5.  Parameter update: adjust `W` in the direction that reduces the loss.

I experimented with training on the dataset and then generated names
using the trained neural-network model.

## Key ideas from Day 2

-   A bigram model predicts the next character using the current
    character.
-   A count matrix can represent character-transition frequencies.
-   Normalizing counts produces probability distributions.
-   Smoothing prevents zero probabilities.
-   Sampling lets a model generate new sequences.
-   One-hot encoding represents categorical inputs numerically.
-   A weight matrix maps input characters to output scores.
-   Softmax converts scores into probabilities.
-   Negative log-likelihood measures prediction error.
-   Backpropagation and gradient descent allow the neural network to
    learn its weights.

## What I want to understand more deeply

This notebook is part of an ongoing learning process. I want to keep
improving my understanding of why the matrix operations work, how
softmax and negative log-likelihood fit together, how gradients change
the weights, and how training affects the generated names.

The goal is not just to get the code running. It is to understand how a
simple language model learns from examples --- and to build a foundation
for understanding more advanced neural networks and language models.

------------------------------------------------------------------------

*Day 2: From character counts to a trainable neural language model.*
