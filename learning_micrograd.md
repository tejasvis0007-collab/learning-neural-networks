# My Neural Network Learning Journey

## Introduction

This repository documents my journey of learning how neural networks
work --- starting from the mathematical foundations and gradually
building the ideas in Python, rather than treating neural networks as
black boxes.

My goal is to understand what happens inside a neural network: how
inputs move through it, how predictions are produced, how errors are
measured, how gradients are calculated, and how the network learns by
updating its parameters.

I am learning by experimenting, writing code, checking outputs, making
mistakes, and fixing them. The work is inspired by Andrej Karpathy's
educational material, especially the ideas behind building a small
automatic-differentiation engine and a neural network from the ground
up.

## What I have explored so far

The current notebook records these stages of learning:

1.  **Differentiation and slopes** --- experimenting with functions,
    small changes in inputs, and estimating slopes numerically.
2.  **A tiny automatic-differentiation engine** --- creating a `Value`
    class that stores numerical data, gradients, operation history, and
    backward functions.
3.  **Backpropagation** --- building a computational graph and
    propagating gradients backwards using the chain rule.
4.  **Visualizing computation** --- tracing and drawing computational
    graphs to see how values and gradients connect.
5.  **Neurons and layers** --- implementing neurons with weights,
    biases, and a `tanh` activation function, then combining neurons
    into layers.
6.  **A multilayer perceptron (MLP)** --- connecting layers to form a
    small neural network.
7.  **Training the network** --- running forward passes, calculating
    prediction loss, computing gradients, resetting accumulated
    gradients, and updating parameters with gradient descent.

## How I am approaching the learning process

I want to understand the reasoning behind each part, not just copy code
that works. For every concept, I aim to:

-   understand the mathematical idea in simple terms;
-   implement it in Python;
-   inspect intermediate values and gradients;
-   test what happens when I change something;
-   debug mistakes and record what they teach me.

The notebook is a work in progress. Code, experiments, and explanations
may change as my understanding improves.

## Current focus

I am currently working on understanding the complete training loop:

**Forward pass → Loss calculation → Zero gradients → Backward pass →
Parameter update**

I am also learning why gradients accumulate, why they need to be reset
between training iterations, and how the learning rate affects parameter
updates and loss.

## Where I want to go next

As I build a stronger foundation, I plan to continue exploring
neural-network architecture, training behaviour, optimization, and the
ideas that make larger deep-learning systems possible.

This is not a finished tutorial or a claim of expertise. It is a record
of learning in public --- including the questions, experiments,
mistakes, and small breakthroughs along the way.

------------------------------------------------------------------------

*Learning by building. Understanding by experimenting.*
