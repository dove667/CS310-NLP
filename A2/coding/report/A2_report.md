# Assignment 2: Word2vec 

张思华 12410106

### Requirement 3

(a) a screenshot of loss change

![alt text](loss.png)

The epochs level log is as follows:
```
Epoch 1 finished, Avg Loss: 2.720776
Epoch 1 finished, Avg Val Loss: 2.778232
New best val loss: 2.778232 at epoch 1
Epoch 2 finished, Avg Loss: 2.393508
Epoch 2 finished, Avg Val Loss: 2.818968
No val improvement for 1 epoch(s). Best: 2.778232 (epoch 1)
Epoch 3 finished, Avg Loss: 2.239451
Epoch 3 finished, Avg Val Loss: 2.845006
No val improvement for 2 epoch(s). Best: 2.778232 (epoch 1)
Early stopping triggered at epoch 3.
Restored best model from epoch 1, val loss 2.778232.
```

The model is designed to train for 5 epochs. We can observe that train loss is steadily decreasing, while the val loss start increasing after the first epoch. So the model  early stops and restores the best model from epoch 1 to prevent overfitting.

(b) how do I determined the train epochs?

The data is split by paragraphs (separated by blank lines) under a ratio of about 0.8:0.2, with the original in-paragraph word order preserved. The split statistics are:

- total paragraphs: 7222
- training paragraphs: 5777
- validation paragraphs: 1445
- training samples: 255325
- validation samples: 49265

I use early stopping on the validation loss with a patience of 2 to determine the effective number of epochs for the default model. As shown above, the model starts to overfit after the first epoch, so the best checkpoint is epoch 1.

### Requirement 4

The default hyperparameters are: `window_size=3`, `k=5`.
I use `window_size=5`, `k=15` as my own hyperparameters. Both models use `emb_size=100` and `min_count=3`. The default model is configured with 5 epochs but early-stopped at epoch 3 (best checkpoint at epoch 1), while my own model is trained for 1 epoch.

The default model's training result is 

```
Epoch 1 finished, Avg Loss: 2.720776
Epoch 1 finished, Avg Val Loss: 2.778232
```

The training result of my own hyperparameters is 

```
Epoch 1 finished, Avg Loss: 2.736910
Epoch 1 finished, Avg Val Loss: 2.777736
```

Note that the loss is not directly comparable between the two models since they have different hyperparameters.

Both models are tested on `questions-words-shakespeare.csv` and the results are as follows:

|model|total_rows|valid_rows|oov_rows|
|-----|---------|----------|--------|
|default_embeddings|2594|988|1606|
|own_embeddings|2594|988|1606|

|model|correct@1|accuracy@1|correct@5|accuracy@5|correct@10|accuracy@10|
|-----|-------|--------|-------|--------|--------|---------|
|default_embeddings|8|0.008097|22|0.022267|36|0.036437|
|own_embeddings|5|0.005061|11|0.011134|19|0.019231|

where `total_rows` is the total number of rows in the test set, `valid_rows` is the number of rows that can be evaluated (i.e., all words in the row are in the vocabulary), `oov_rows` is the number of rows that cannot be evaluated due to out-of-vocabulary words, `correct@1` is the number of rows that are correctly predicted at the top-1 level, `accuracy@1` is the ratio of top-1 correct predictions to valid rows, `correct@5` is the number of rows where the correct answer appears in the top-5 predictions, `accuracy@5` is the ratio of top-5 correct predictions to valid rows, `correct@10` is the number of rows where the correct answer appears in the top-10 predictions, and `accuracy@10` is the ratio of top-10 correct predictions to valid rows.

We can see that both models perform very poorly on the test set, and the default model performs better than my own model. To test the embeding quality, I conduct a sanity check: `London is to England as Paris is to ?` 
Top 10 predictions of the default model are as follows:
```
[('rescue', 0.8917108178138733),
 ("saw'st", 0.8912250995635986),
 ('bereft', 0.8785712122917175),
 ("york's", 0.8743358254432678),
 ('frantic', 0.8726273775100708),
 ("fear'd", 0.8701652884483337),
 ('warwick', 0.8677660226821899),
 ('demand', 0.8676763772964478),
 ('proclamation', 0.862457275390625),
 ('whoever', 0.8595489263534546)]
```

Most of them are irrelevant to the question. Then I test cosine similarity between the embeddings of `France` and `England - London + Paris`. The result is `0.641836`, which is still not good enough to be considered a successful prediction. Overall, the embedding quality is not very good, which might be due to the small size of the training corpus or model capacity.


### Requirement 5

I use trancated SVD to reduce the dimension of the embeddings to 2. The visualization of the reduced embeddings is shown below:

![alt text](visualization.png)

As we can see, the words distribution reveals a moderate semantic pattern. Eg, in default embeddings visualization, the difference vector between `king` and `queen` is similar to the one between `sister` and `brother` w.r.t direction (not necessary magnitude). However the difference vector between `king` and `queen` is not quite similar to the one between `man` and `woman`.

In terms of the own embedding, the difference vector between `king` and `queen` is similar to the one between `man` and `woman` w.r.t direction (not necessary magnitude).

Conclusion is that the embeddings do capture some semantic relationships between words, but not strongly consistent to human expections. We can say that the embeddings quality is not as good as expected, but it is also possible that the semantic relationships and patterns between words are subtle and way more complex than we simply expected.