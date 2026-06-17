# CS310 Assignment 1: Neural Network for Text Classification — Report

### 12410106 张思华

## 1. Data Processing

### 1.1 Dataset

The Chinese humor detection dataset contains **12,677 training** samples and **651 test** samples. Each sample is a sentence labeled as humor (1) or non-humor (0). The dataset is imbalanced, with a majority of negative samples (train: 9,031 negative vs 3,646 positive).

### 1.2 Tokenizer Comparison

Two tokenizers were implemented:

| Tokenizer | Vocabulary Size | Strategy |
|-----------|----------------|----------|
| CharTokenizer (basic) | 2,687 | Single Chinese character per token; non-Chinese tokens discarded |
| AdvancedTokenizer | 6,018 | Multi-character words via jieba; English words, numbers, and punctuation retained |

The advanced tokenizer produces a vocabulary roughly **2.2× larger** than the basic character-level tokenizer because:

1. **Multi-character words**: jieba segments text into meaningful words (e.g., "油条", "保姆"), each becoming a separate vocabulary entry.
2. **Retained non-Chinese tokens**: English words, numbers, and punctuation are kept as separate tokens, which the basic tokenizer discards entirely.
3. **Trade-off**: A larger vocabulary increases model parameters (embedding matrix size) but captures richer semantic meaning per token, potentially improving classification performance.

## 2. Model Architecture

A bag-of-words classifier was built using `nn.EmbeddingBag` with the following architecture:

```
TextClassifier(
  (embedding): EmbeddingBag(6018, 32, mode='mean')
  (fc): Sequential(
    (0): Linear(in_features=32, out_features=64, bias=True)
    (1): ReLU()
    (2): Dropout(p=0.4, inplace=False)
    (3): Linear(in_features=64, out_features=32, bias=True)
    (4): ReLU()
    (5): Dropout(p=0.4, inplace=False)
    (6): Linear(in_features=32, out_features=2, bias=True)
  )
) 
```

- **EmbeddingBag** (dim=32): aggregates token embeddings into a fixed-size sentence representation via mean pooling.
- **2 hidden layers** (64, 32) with ReLU activation and dropout (0.4) for regularization.

## 3. Training and Evaluation

### 3.1 Training Setup

- **Optimizer**: Adam (lr=5e-3)
- **Loss**: CrossEntropyLoss
- **Batch size**: 64
- **Epochs**: 10
- **Validation split**: 10% of training data

### 3.2 Training Progress

| Epoch | Train Loss | Train Acc | Val Acc | Val F1 |
|-------|-----------|-----------|---------|--------|
| 1 | 0.6034 | 0.7058 | 0.7222 | 0.0000 |
| 5 | 0.3704 | 0.8381 | 0.6906 | 0.3352 |
| 10 | 0.1502 | 0.9430 | 0.6503 | 0.3470 |

Training loss decreased steadily and training accuracy reached 94.30%. The gap between training and validation accuracy suggests overfitting, which is expected given the small dataset and model capacity.

### 3.3 Final Test Results

| Metric | Score |
|--------|-------|
| **Accuracy** | 0.6743 |
| **Precision** | 0.3735 |
| **Recall** | 0.3647 |
| **F1 Score** | 0.3690 |

The majority-class baseline accuracy is **0.7389** (always predicting non-humor). The model's test accuracy of 0.6743 is slightly below this baseline, indicating the model trades overall accuracy for better minority-class recall. The moderate precision/recall on the humor class reflects the challenge of humor detection with a simple BOW model on an imbalanced dataset.
