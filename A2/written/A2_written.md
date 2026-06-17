## Assignment 2 (written)

12410106 张思华

Consider the learning objective of word2vec with SkipGram architecture:
to predict a probability of an outside word $o$ given a specific center $c$, and the probability is modeled by a naïve softmax function:

$$
P(o|c) = \frac{\exp({\boldsymbol{u}_o}^\top \boldsymbol{v}_c)}{\sum_{w \in \text{Vocab}} \exp({\boldsymbol{u}_w}^\top \boldsymbol{v}_c)}
$$

Here $\boldsymbol{u}_o, \boldsymbol{v}_c \in \mathbb{R}^d$ are the word vectors/embeddings to be learned, and "Vocab" indicates the entire vocabulary. The parameters for all words in the vocabulary are stored in two matrices, $\mathbf{U}, \mathbf{V} \in \mathbb{R}^{d \times |\text{Vocab}|}$. For example, the $o$-th column in $\mathbf{U}$ is the outside vector $\boldsymbol{u}_o$, and the $c$-th column in $\mathbf{V}$ is the center vector $\boldsymbol{v}_c$.

**1)** Suppose for a particular center word $c$ and outside word $o$, let $\boldsymbol{y}$ be the true distribution and $\hat{\boldsymbol{y}}$ be the predicted distribution. Both $\boldsymbol{y}$ and $\hat{\boldsymbol{y}}$ are vectors with length equal to the vocabulary size. For $\boldsymbol{y}$, the $o$-th entry is $y_o = 1$ and all other entries $y_w = 0 \ (w \neq o)$; for $\hat{\boldsymbol{y}}$, the $o$-th entry $\hat{y}_o$ is a scalar representing the probability $P(o|c)$, and $\hat{y}_w$ at $w$-th entries ($w \neq o$) are probabilities for other outside words.

Show that the cross-entropy loss $J(\boldsymbol{y}, \hat{\boldsymbol{y}}) = - \log(\hat{y}_o)$. You may describe your answer in words.
*(1 points)*

**Answer**

The cross-entropy loss is defined as:
$$
J(\boldsymbol{y}, \hat{\boldsymbol{y}}) = - \sum_{w \in \text{Vocab}} y_w \log(\hat{y}_w)
$$

Given that $\boldsymbol{y}$ is a one-hot vector with $y_o = 1$ and $y_w = 0$ for $w \neq o$, the sum reduces to just the term corresponding to the true outside word $o$:
$$
J(\boldsymbol{y}, \hat{\boldsymbol{y}}) = - y_o \log(\hat{y}_o) = - 1 \cdot \log(\hat{y}_o) = - \log(\hat{y}_o)
$$


---

**2)** The cross-entropy loss $J$ is a function of $\boldsymbol{v}_c$, $o$, and $\mathbf{U}$, because $\hat{\boldsymbol{y}}$ are computed from them, and $\boldsymbol{y}$ is determined by $o$.

Compute the partial derivative $\frac{\partial J}{\partial \boldsymbol{v}_c}$. Please write the final answer in terms of $\boldsymbol{y}$, $\hat{\boldsymbol{y}}$, and $\mathbf{U}$. Do not use specific elements like $\boldsymbol{u}_w$ or $\hat{y}_w$.
*(5 points)*

**Answer**

We know that $J = - \log(\hat{y}_o)$, and $\hat{y}_o$ is defined as:

$$
\hat{y}_o = \frac{\exp({\boldsymbol{u}_o}^\top \boldsymbol{v}_c)}{\sum_{w \in \text{Vocab}} \exp({\boldsymbol{u}_w}^\top \boldsymbol{v}_c)}
$$

Using the chain rule, we can compute the partial derivative of $J$ with respect to $\boldsymbol{v}_c$:

$$\frac{\partial J}{\partial \boldsymbol{v}_c} = \frac{\partial J}{\partial \hat{y}_o} \cdot \frac{\partial \hat{y}_o}{\partial \boldsymbol{v}_c}$$

First, we compute $\frac{\partial J}{\partial \hat{y}_o}$:

$$
\frac{\partial J}{\partial \hat{y}_o} = -\frac{1}{\hat{y}_o}
$$

Next, we compute $\frac{\partial \hat{y}_o}{\partial \boldsymbol{v}_c}$:

$$
\frac{\partial \hat{y}_o}{\partial \boldsymbol{v}_c}
=\frac{ e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c} \boldsymbol{u}_o (\sum_w e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}) - e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c} \sum_w e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}\boldsymbol{u}_w}{(\sum_w e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c})^2} \\ = \frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{\sum_w e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}}\left(\boldsymbol{u}_o - \sum_w \frac{e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}}{(\sum_{k} e^{\boldsymbol{u}_k^\top \boldsymbol{v}_c})}\boldsymbol{u}_w\right) \\ = 
\hat{y}_o \left(\boldsymbol{u}_o - \sum_{w} \hat{y}_w \boldsymbol{u}_w\right)
$$



Combining these, we get:

$$
\frac{\partial J}{\partial \boldsymbol{v}_c}
= -\frac{1}{\hat{y}_o} \cdot \hat{y}_o \left(\boldsymbol{u}_o - \sum_{w \in \text{Vocab}} \hat{y}_w \boldsymbol{u}_w\right)
= \sum_{w \in \text{Vocab}} \hat{y}_w \boldsymbol{u}_w - \boldsymbol{u}_o
$$

Since $\boldsymbol{y}$ is one-hot, this can be written as:

$$
\frac{\partial J}{\partial \boldsymbol{v}_c} = \sum_{w \in \text{Vocab}} (\hat{y}_w - y_w) \boldsymbol{u}_w
$$

In matrix form:

$$
\frac{\partial J}{\partial \boldsymbol{v}_c} = \mathbf{U}(\hat{\boldsymbol{y}} - \boldsymbol{y})
$$


---

**3)** Compute the partial derivatives of $J$ with respect to each of the outside word vectors $\boldsymbol{u}_w$. There will be two cases: $w = o$ for the true outside word; $w \neq o$ for other words.

Please write the final answer in terms of $\boldsymbol{y}$, $\hat{\boldsymbol{y}}$, and $\boldsymbol{v}_c$, and you can use subscript (e.g., $\hat{y}_w$ or $y_w$).
*(4 points)*

**Answer**

Using the chain rule, we can compute the partial derivative of $J$ with respect to $\boldsymbol{u}_w$:

$$\frac{\partial J}{\partial \boldsymbol{u}_w} = \frac{\partial J}{\partial \hat{y}_o} \cdot \frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_w}$$

where

$$
\hat{y}_o = \frac{\exp({\boldsymbol{u}_o}^\top \boldsymbol{v}_c)}{\sum_{w \in \text{Vocab}} \exp({\boldsymbol{u}_w}^\top \boldsymbol{v}_c)}
$$

$$
\frac{\partial J}{\partial \hat{y}_o} = -\frac{1}{\hat{y}_o}
$$

We only need to compute $\frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_w}$

Case 1: $w = o$

$$
\frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_o}
= \frac{\partial}{\partial \boldsymbol{u}_o}
\left(
\frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{\sum_{k \in \text{Vocab}} e^{\boldsymbol{u}_k^\top \boldsymbol{v}_c}}
\right)
$$

Let $S = \sum_{k \in \text{Vocab}} e^{\boldsymbol{u}_k^\top \boldsymbol{v}_c}$.

$$
\frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_o}
=\frac{\left(e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}\boldsymbol{v}_c\right)S - e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}\left(e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}\boldsymbol{v}_c\right)}{S^2}
$$

$$
= \frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{S}
\left(1-\frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{S}\right)\boldsymbol{v}_c
= \hat{y}_o(1-\hat{y}_o)\boldsymbol{v}_c
$$

So,

$$
\frac{\partial J}{\partial \boldsymbol{u}_o}
= -\frac{1}{\hat{y}_o}\cdot \hat{y}_o(1-\hat{y}_o)\boldsymbol{v}_c
= (\hat{y}_o-1)\boldsymbol{v}_c
= (\hat{y}_o-y_o)\boldsymbol{v}_c
$$

Case 2: $w \neq o$

For $w \neq o$, differentiating softmax gives:

$$
\frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_w}
= \frac{\partial}{\partial \boldsymbol{u}_w}
\left(
\frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{\sum_{k \in \text{Vocab}} e^{\boldsymbol{u}_k^\top \boldsymbol{v}_c}}
\right)
$$

Since $w \neq o$, the numerator does not depend on $\boldsymbol{u}_w$. With $S = \sum_{k \in \text{Vocab}} e^{\boldsymbol{u}_k^\top \boldsymbol{v}_c}$, we have:

$$
\frac{\partial \hat{y}_o}{\partial \boldsymbol{u}_w}
= - \frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}\left(e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}\boldsymbol{v}_c\right)}{S^2}
= -\frac{e^{\boldsymbol{u}_o^\top \boldsymbol{v}_c}}{S}\cdot \frac{e^{\boldsymbol{u}_w^\top \boldsymbol{v}_c}}{S}\boldsymbol{v}_c
= -\hat{y}_o\hat{y}_w\boldsymbol{v}_c
$$

So,

$$
\frac{\partial J}{\partial \boldsymbol{u}_w}
= -\frac{1}{\hat{y}_o}\cdot(-\hat{y}_o\hat{y}_w\boldsymbol{v}_c)
= \hat{y}_w\boldsymbol{v}_c
= (\hat{y}_w-y_w)\boldsymbol{v}_c
$$

Combining both cases, the final answer is:

$$
\frac{\partial J}{\partial \boldsymbol{u}_w} = (\hat{y}_w - y_w)\boldsymbol{v}_c, \quad \forall w \in \text{Vocab}
$$

Equivalently, for all outside vectors in matrix form:

$$
\frac{\partial J}{\partial \mathbf{U}} = \boldsymbol{v}_c(\hat{\boldsymbol{y}}-\boldsymbol{y})^\top
$$


