# Day 4 -- Neural Networks: Initialization, Activations and Training

## 1. What this notebook is about

In this notebook, I revisited the character-level MLP and focused on
making its training more stable.

The main questions explored were:

-   How should weights be initialized?
-   Why should the initial output logits be close to zero?
-   What happens when `tanh` activations become saturated?
-   How do we monitor training and evaluate the model?

The model learns to predict the next character from the previous three
characters and can generate names after training.

## 2. Dataset and character representation

### Vocabulary

-   `chars` stores all unique characters found in the dataset.
-   `stoi` maps each character to an integer.
-   `itos` maps an integer back to its character.
-   `.` is assigned index `0` and represents the end of a word.

### Context window

`block_size = 3` means the model uses the previous three characters to
predict the next character.

For every word, `build_dataset()` creates:

-   `X`: the previous three characters, represented as integers.
-   `Y`: the next character the model should predict.

The dataset is divided into: - 80% training data - 10%
development/validation data - 10% test data

**Understand:** training data teaches the model; validation data helps
evaluate it during development; test data is held back for a final
evaluation.

## 3. Embeddings and the MLP

The important dimensions are:

-   `n_embd = 10`: each character gets a 10-dimensional embedding.
-   `n_hidden = 200`: the hidden layer has 200 neurons.
-   `block_size = 3`: three character embeddings are concatenated.

The embedding table is:

`C = torch.randn((vocab_size, n_embd))`

`C[Xb]` looks up the embedding vector for every character in the batch.

`emb.view(emb.shape[0], -1)` concatenates the three embeddings into one
vector per example.

The model then performs:

1.  Linear transformation: `hpreact = embcat @ W1 + b1`
2.  Non-linearity: `h = torch.tanh(hpreact)`
3.  Output projection: `logits = h @ W2 + b2`
4.  Loss calculation: `F.cross_entropy(logits, Yb)`

**Understand:** the hidden layer learns useful representations, and the
output layer produces a score (logit) for every possible next character.

## 4. Weight initialization

Initialization means choosing the starting values of the network's
weights before training.

Bad initialization can make signals and gradients too large or too small
as they pass through layers.

### Standard deviation

Standard deviation tells us how spread out a group of numbers is.

For example:

-   `torch.randn(1000)` produces values with standard deviation
    approximately 1.
-   `torch.randn(1000) * 0.2` produces values with standard deviation
    approximately 0.2.

Multiplying random values by a number changes their scale.

### Fan-in and gain

-   **Fan-in**: number of inputs coming into a neuron.
-   **Gain**: a scaling factor chosen according to the activation
    function.

For the hidden layer:

`fan_in = n_embd * block_size = 10 * 3 = 30`

For `tanh`, the initialization used here is:

`gain / sqrt(fan_in)`

with gain approximately `5/3`.

This helps keep the scale of activations under control at the beginning
of training.

**Remember:** initialization is not about choosing perfect weights. It
is about giving the network a healthy starting point.

## 5. Why the output layer is initialized near zero

The notebook uses:

-   `W2` initialized with a small scale (`* 0.01`)
-   `b2` initialized to zero

This makes the initial logits close to zero.

When all logits are zero, softmax gives an approximately uniform
probability distribution across the vocabulary.

If there are 27 possible characters, the expected initial loss is:

`-log(1/27) = log(27)`

This is a useful sanity check. If the initial loss is very different,
inspect the model's initial outputs and loss calculation.

**Understand:** before learning anything, the model should not be
extremely confident about one character.

## 6. Tanh saturation and vanishing gradients

The `tanh` function maps its input to a value between -1 and +1.

-   Inputs near zero are in the steep part of the curve.
-   Very large positive inputs produce outputs near +1.
-   Very large negative inputs produce outputs near -1.

When `tanh` is near -1 or +1, its derivative becomes very small.

That means very little gradient flows backward through that neuron. This
is one form of the **vanishing gradient problem**.

The notebook checks the distribution of `h` using a histogram:

`plt.hist(h.view(-1).tolist(), 50)`

If many activations are concentrated near -1 and +1, many neurons are
saturated.

**Understand:** we generally want activations to use the useful,
non-saturated part of the `tanh` curve rather than being pushed to its
extremes.

## 7. Training loop

The training loop follows the same four major stages:

1.  **Mini-batch:** randomly select a small group of training examples.
2.  **Forward pass:** calculate predictions and loss.
3.  **Backward pass:** calculate gradients using `loss.backward()`.
4.  **Update:** change parameters using gradient descent.

Important operations:

-   `torch.randint(...)`: selects random training examples.
-   `p.grad = None`: clears old gradients.
-   `loss.backward()`: calculates gradients.
-   `p.data += -lr * p.grad`: updates parameters in the negative
    gradient direction.

### Learning-rate decay

The notebook uses:

-   `lr = 0.1` for the first 100,000 steps.
-   `lr = 0.01` afterwards.

The learning rate controls the size of each parameter update. Reducing
it later allows smaller adjustments.

### Tracking loss

`lossi.append(loss.log10().item())` stores the base-10 logarithm of the
loss for plotting.

The loss curve helps us see whether training is progressing.

## 8. Evaluation

`split_loss()` evaluates the model on the training and validation
datasets.

The decorator:

`@torch.no_grad()`

disables gradient tracking during evaluation because we are not updating
parameters.

Compare training and validation loss:

-   Both high and similar: the model may be underfitting.
-   Training loss much lower than validation loss: possible overfitting.
-   Both improving: the model is learning useful patterns.

These are diagnostic clues, not absolute rules.

## 9. Sampling from the trained model

The notebook generates names one character at a time.

The process:

1.  Start with an empty context represented by `[0, 0, 0]`.
2.  Pass the context through the network.
3.  Convert logits into probabilities using `F.softmax`.
4.  Sample a character using `torch.multinomial`.
5.  Shift the context window and append the sampled character.
6.  Stop when the model samples `.`.

This is autoregressive generation: each new prediction becomes part of
the context for the next prediction.

## 10. What I should remember

### Concepts to understand deeply

-   What embeddings represent.
-   What fan-in and gain mean.
-   Why initialization affects activation and gradient scales.
-   Why output logits are initialized near zero.
-   Why `tanh` saturation causes small gradients.
-   The forward pass, backward pass and parameter update.
-   The difference between training, validation and test data.
-   How softmax and sampling generate characters.

### Code I should be able to recognize or regenerate

-   Building `stoi` and `itos`.
-   Creating the dataset with a sliding context window.
-   Defining the MLP forward pass.
-   The standard PyTorch training loop.
-   Plotting loss and activation histograms.
-   Evaluating loss and sampling from the model.

I do not need to memorize every line. I should be able to explain what
each stage does and rebuild the code with documentation or AI
assistance.

## 11. Questions to test my understanding

1.  Why do we divide the weights by the square root of fan-in?
2.  What happens to the gradient when `tanh` outputs values close to -1
    or +1?
3.  Why do we initialize the final layer's weights with a small scale?
4.  What is the difference between logits and probabilities?
5.  Why do we use `@torch.no_grad()` during evaluation?
6.  Why does the context window shift after every generated character?
