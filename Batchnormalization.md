# Batch Normalization -- From a Single MLP to a Deeper Neural Network

## 1. What this notebook is about

This notebook explores **Batch Normalization (BatchNorm)** and then
builds a deeper neural network using small Python classes that follow
the basic interface of PyTorch modules.

The main goals are:

-   Understand why hidden-layer pre-activations need controlled
    distributions.
-   Normalize activations using batch statistics.
-   Learn the purpose of BatchNorm's scale and shift parameters.
-   Maintain running statistics for evaluation.
-   Build reusable `Linear`, `BatchNorm1d` and `Tanh` classes.
-   Inspect activation, gradient and parameter-update distributions in a
    deep network.

The character-level task remains the same: predict the next character
from a context of three characters.

## 2. Why Batch Normalization?

A linear layer produces pre-activations. In this notebook, these are
stored in `hpreact`.

If their values become too large, applying `tanh` can push many
activations close to -1 or +1.

In those saturated regions, the derivative of `tanh` is small. This can
make gradient flow difficult.

BatchNorm aims to normalize the pre-activations so that each feature has
a more controlled distribution.

## 3. The normalization formula

For a mini-batch, calculate the mean and standard deviation of each
feature:

`mean = x.mean(0, keepdim=True)`

`std = x.std(0, keepdim=True)`

Then normalize:

`x_normalized = (x - mean) / std`

This shifts the feature to have approximately zero mean and scales it to
have approximately unit standard deviation.

In the notebook, this is applied to `hpreact`:

`hpreact = (hpreact - bnmeani) / bnstdi`

The dimension `0` means that statistics are calculated across the
examples in the batch, separately for each hidden neuron.

`keepdim=True` keeps the dimension so broadcasting works when
subtracting and dividing.

## 4. Scale and shift: BatchNorm is learnable

If BatchNorm only normalized values, it would always force them to a
fixed scale and location.

Instead, it introduces two learnable parameters:

-   `bngain` (often called gamma): controls scale.
-   `bnbias` (often called beta): controls shift.

The full formula is:

`output = gamma * ((x - mean) / std) + beta`

In the notebook:

-   `bngain = torch.ones((1, n_hidden))`
-   `bnbias = torch.zeros((1, n_hidden))`

Starting with gain 1 and bias 0 means the initial scale-and-shift
operation does not undo normalization.

During training, these parameters can learn the scale and shift that are
useful for the task.

**Understand:** BatchNorm normalizes the activations, but the network
still gets to learn their preferred scale and offset.

## 5. Running statistics

A mini-batch is only a small sample of the training data. Its mean and
standard deviation can vary from batch to batch.

During training, the notebook maintains running estimates:

-   `bnmean_running`
-   `bnstd_running`

The update has the form:

`running = 0.999 * running + 0.001 * current_batch_statistic`

This is an exponential moving average. Recent batch statistics gradually
influence the running estimate.

The update is inside:

`with torch.no_grad():`

because running statistics are buffers, not parameters learned through
backpropagation.

### Why do we need running statistics?

During training, we can normalize using the current mini-batch.

During evaluation, we want predictions that do not depend on whichever
examples happen to be grouped into a batch. We therefore use the stored
running statistics.

The notebook's `split_loss()` uses:

`hpreact = bngain * (hpreact - bnmean_running) / bnstd_running + bnbias`

**Important detail:** this notebook tracks a running standard deviation
directly. The later `BatchNorm1d` class instead tracks running variance
and takes its square root during normalization.

## 6. The training and evaluation difference

The manually implemented BatchNorm has two modes:

-   **Training:** calculate mean and variance from the current batch,
    then update running statistics.
-   **Evaluation:** use the stored running mean and variance.

This distinction is essential because evaluation should not keep
changing the running statistics.

The notebook sets:

`layer.training = False`

before evaluating the deeper model.

## 7. Building reusable layer classes

The notebook then moves from manually writing every operation to
creating classes with a common API.

This is similar to how PyTorch modules are organized.

### Linear

A `Linear` layer performs:

`output = x @ weight + bias`

Its constructor creates the weights and optional bias. Its `__call__`
method performs the forward pass. Its `parameters()` method returns the
trainable tensors.

The `bias=False` option allows a layer to omit its bias.

### BatchNorm1d

The class stores:

-   `eps`: a small constant added for numerical stability.
-   `momentum`: controls how quickly running statistics update.
-   `training`: determines whether to use batch or running statistics.
-   `gamma` and `beta`: learnable scale and shift.
-   `running_mean` and `running_var`: running statistics.

Its forward pass:

1.  Select batch statistics or running statistics, depending on mode.
2.  Normalize the input.
3.  Apply gamma and beta.
4.  During training, update the running statistics without tracking
    gradients.

The normalization formula in this class is:

`xhat = (x - xmean) / torch.sqrt(xvar + eps)`

`output = gamma * xhat + beta`

### Tanh

The `Tanh` class applies:

`torch.tanh(x)`

It has no trainable parameters, so its `parameters()` method returns an
empty list.

## 8. Building a deeper network

The `layers` list stacks multiple blocks:

`Linear -> BatchNorm1d -> Tanh`

This pattern is repeated several times, followed by an output projection
and BatchNorm layer.

Instead of manually writing every forward operation, the notebook uses:

`for layer in layers:` `x = layer(x)`

This makes the network easier to extend and organize.

The parameters are collected using:

`parameters = [C] + [p for layer in layers for p in layer.parameters()]`

This gathers the embedding table and the parameters from every layer
into one list.

The training loop can then update all parameters in the same way.

## 9. Initialization of the final layer

The notebook applies:

`layers[-1].gamma *= 0.1`

This reduces the scale of the final BatchNorm layer's learned scale
parameter at initialization.

The intention is to make the initial output logits less confident,
rather than starting with an unnecessarily strong output distribution.

## 10. Inspecting activations

The notebook plots activation distributions for each `Tanh` layer.

It calculates:

-   Mean: the average activation.
-   Standard deviation: how spread out activations are.
-   Saturation percentage: percentage of activations for which
    `abs(t) > 0.97`.

Why is this useful?

If a large percentage of activations are near -1 or +1, those neurons
are in the saturated region of `tanh`.

The histogram helps us see how activation distributions change across
layers.

## 11. Inspecting gradients

The notebook uses:

`layer.out.retain_grad()`

Normally, PyTorch retains gradients for leaf tensors such as parameters.
Intermediate activations are non-leaf tensors, so their gradients are
not retained by default.

`retain_grad()` allows us to inspect the gradients flowing through those
intermediate outputs after `loss.backward()`.

The notebook plots gradient distributions for the `Tanh` layers.

This helps investigate whether gradients are becoming too small or
behaving differently across depth.

## 12. Parameter gradients and update-to-data ratio

The notebook also inspects the gradients of the weight matrices.

It calculates:

`grad.std() / p.std()`

This compares the spread of the parameter gradients with the spread of
the parameter values.

It also tracks:

`((lr * p.grad).std() / p.data.std()).log10()`

This is the logarithm of the ratio between the scale of the parameter
update and the scale of the parameter itself.

The plotted reference line is at `-3`, corresponding to a ratio of
approximately `0.001`.

**Interpretation:** this diagnostic helps us understand whether updates
are tiny or large relative to the parameter values. It is a diagnostic,
not a universal target that every layer must hit exactly.

## 13. Training the deeper model

The same overall training structure is used:

1.  Sample a mini-batch.
2.  Look up embeddings.
3.  Pass the input through every layer.
4.  Calculate cross-entropy loss.
5.  Clear gradients.
6.  Run backpropagation.
7.  Update all parameters.
8.  Track loss and update-to-data ratios.

The learning rate is reduced later in training.

The notebook currently contains:

`if i >= 1000:` `break`

This deliberately stops the loop after 1,000 iterations, rather than
completing the configured 200,000 steps. Keep this in mind when
interpreting its training results.

## 14. What I should remember

### Concepts to understand deeply

-   Why BatchNorm is useful.
-   How mean and standard deviation normalize features.
-   Why BatchNorm has learnable gamma and beta.
-   The difference between batch statistics and running statistics.
-   Why training and evaluation use different statistics.
-   The role of `eps` and `momentum`.
-   How reusable layer classes work.
-   Why we inspect activation and gradient distributions.
-   What the update-to-data ratio tells us.

### Code I should be able to recognize or regenerate

-   Computing batch mean and variance.
-   Applying the BatchNorm formula.
-   Updating running statistics inside `torch.no_grad()`.
-   Writing simple `Linear`, `BatchNorm1d` and `Tanh` classes.
-   Collecting parameters from a list of layers.
-   Passing data through layers in a loop.
-   Using `retain_grad()` to inspect intermediate gradients.
-   Switching layers into evaluation mode.

I do not need to memorize every line. I should understand the purpose of
each component and be able to rebuild it with documentation or AI
assistance.

## 15. Questions to test my understanding

1.  Why do we normalize each hidden feature across the batch?
2.  What are gamma and beta responsible for?
3.  Why can't we simply use the current batch's mean and variance during
    evaluation?
4.  What is the difference between running variance and running standard
    deviation?
5.  Why is the running-statistics update inside `torch.no_grad()`?
6.  What does `layer.out.retain_grad()` allow us to inspect?
7.  What does the saturation percentage tell us?
8.  What does the update-to-data ratio measure?
9.  Why do we use a loop to pass data through the `layers` list?
10. What is the difference between a trainable parameter and a
    running-statistics buffer?
