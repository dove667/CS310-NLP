# CS310 Natural Language Processing 
## Assignment 3: Pretraining a GPT-2 model

张思华 12410106

### Requirement 1

I collect data from wiki_zh using a python script, and randomly select 10% entries as test set, which is saved in `wikizh_test.txt`. The rest 90% entries are used as training set and saved in `wikizh_train.txt`. The data is already cleaned. By concatenating “title” and “text” fields of each json object, the data contains only Chinese characters, punctuation, and some special characters. 

### Requirement 2

I train a Byte-Level BPE tokenizer on the training set using the `tokenizers` library. The tokenizer is trained with a vocabulary size of 52,000 and a minimum frequency of 2. The trained tokenizer is saved as `wikizh_tokenizer_from_scratch.json`. 

Then I compare my tokenizer with the pre-trained GPT-2 tokenizer, illustrated as below:

![tokenizer](imgs/bpe.png)

Two salient differences are observed:
- My tokenizer uses 5 tokens to encode the sample text, while the GPT-2 tokenizer uses 16 tokens.
- My tokenizer successfully decodes the tokenized text token by token, while the output of the GPT-2 tokenizer is some unreadable characters at token level. However both tokenizers can decode the whole tokenized text correctly at the sentence level.

These two differences are mainly due to the fact that my tokenizer is trained on the chinese wiki dataset, while the GPT-2 tokenizer is trained on English text. Many co-occurring Chinese characters bytes are merged into one token in my tokenizer.

Then I use my tokenizer to tokenize wiki_zh dataset. The resulting statistics are shown below:
```
===== train =====
characters: 398969326
utf8_bytes: 1087797168
total_tokens: 232322214
unique_tokens: 51979
tokens_per_character: 0.582306

===== test =====
characters: 43971942
utf8_bytes: 119900992
total_tokens: 25644169
unique_tokens: 51873
tokens_per_character: 0.583194

===== combined =====
total_tokens(train+test): 257966383
unique_tokens(train+test): 51980
Saved stats JSON to: stats.json
```
There are about 258 million tokens in total.

### Requirement 3

The models hyperparameters are set as follows:
```
GPT_CONFIG_124M = {
    "vocab_size": 52000,  # Should match tokenizer vocab size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False,  # Query-key-value bias
    }
```
Total model parameters: 165,686,784 (165.69M).Vocab size is the same as tokenizer's.

### Requirement 4

Training parameters are set as follows:

```
--n_epochs = 1
--batch_size = 8
--lr = 3e-4 # initial learning rate
--warmup_steps = 300
--min_lr_ratio = 0.1
--lr_decay_start_ratio = 0.85
--amp
--amp_dtype = bf16
```
Total training steps are 59,277. The learning rate is decayed to 10% of the initial learning rate at step 50,386 (85% of total steps).

The train test split ratio is 90:10. The training is performed on a single Quadro RTX 8000 GPU, and it takes about 23 hours to complete one epoch (total_steps=59277).

The loss curve is shown below:

![loss curve](imgs/loss.png)

The final log is 
```
Epoch 1/1, Step 59200, LR: 3.00e-05, Train Loss: 3.6481, Val Loss: 4.5769
Tokens Seen: 484966400, Elapsed Time: (23, 2, 2)
```

Tokens seen is almost twice as many as total tokens in the training set. This is due to the fact that the `stride` parameter of dataloader is set to `model.pos_emb.num_embeddings // 2`, which means that the training samples are generated with 50% overlap.