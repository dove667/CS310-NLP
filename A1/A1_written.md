# CS310 Natural Language Processing

## Assignment 1 (written)

### 12410106 张思华

### Q1 

The Cross Entropy Loss is defiened as:

$$L = -\sum_{i=1}^{N} y_i \log(o_i)$$

Where $N$ is the number of classes, $y_i$ is the true label (one-hot encoded), and $o_i$ is the predicted probability for class $i$.

Because $y_i$ is one-hot encoded, only the term corresponding to the true class contributes to the loss. Hence the loss can also be interpreted as:

$$L = -\log(o_{true})$$

In terms of binary classification, where we have two classes (positive and negative), the output $\hat y$ represents the predicted probability of the positive class. So the logits vector is $\bold o = [\hat y, 1-\hat y]$. The first element $\hat y$ corresponds to the positive class, and the second element $1-\hat y$ corresponds to the negative class. The true label $y = 1$ if it's positive, and $y = 0$ if it's negative. So label vector $\bold y$ is $[y, 1-y]$.

Therefore, the loss can be expressed as:

$$L = -\sum_{i=1}^{2} y_i \log(o_i) = -[y \log(\hat y) + (1-y) \log(1-\hat y)]$$

### Q2

the gradient w.r.t the ith unit $\frac{\partial L}{\partial z_i}$ 

$$\frac{\partial L}{\partial z_i} = \sum_{j=1}^{N} \frac{\partial L}{\partial o_j} \cdot \frac{\partial o_j}{\partial z_i}$$

where $\frac{\partial L}{\partial o_j} = -\frac{y_j}{o_j}$ and $\frac{\partial o_j}{\partial z_i}$ is the derivative of the softmax function.

$$\frac{\partial o_j}{\partial z_i} = \frac{\partial}{\partial z_i} \left( \frac{e^{z_j}}{\sum_{k=1}^{N} e^{z_k}} \right)$$

the result depends on whether $i=j$ or not. If $i=j$, we have:

$$\frac{\partial o_j}{\partial z_i} = \frac{e^{z_i}(\sum_{k=1}^{N} e^{z_k} - e^{z_i})}{(\sum_{k=1}^{N} e^{z_k})^2} = o_j (1 - o_i)$$

If $i \neq j$, we have:

$$\frac{\partial o_j}{\partial z_i} = -\frac{e^{z_j}}{\left(\sum_{k=1}^{N} e^{z_k}\right)^2} \cdot e^{z_i} = -o_j o_i$$

Therefore, the gradient can be unified as:

$$\frac{\partial o_j}{\partial z_i} = o_j (\delta_{ij} - o_i)$$

where $\delta_{ij}$ is the Kronecker delta, which is 1 if $i=j$ and 0 otherwise.

So the final gradient is:

$$\frac{\partial L}{\partial z_i} = \sum_{j=1}^{N} -\frac{y_j}{o_j} \cdot o_j (\delta_{ij} - o_i) = \sum_{j=1}^{N} -y_j (\delta_{ij} - o_i)$$

Expanding the sum:

$$\frac{\partial L}{\partial z_i} = -y_i(1-o_i) + \sum_{j \neq i} y_j o_i = -y_i + y_i o_i + o_i \sum_{j \neq i} y_j$$

Since $\bold y$ is one-hot encoded, $\sum_{j=1}^{N} y_j = 1$, and thus $\sum_{j \neq i} y_j = 1 - y_i$. Substituting:

$$\frac{\partial L}{\partial z_i} = -y_i + y_i o_i + o_i(1-y_i) = -y_i + o_i$$

Therefore:

$$\boxed{\frac{\partial L}{\partial z_i} = o_i - y_i}$$
