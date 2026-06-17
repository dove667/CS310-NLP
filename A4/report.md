# CS310 Natural Language Processing 

## Assignment 4: SFT for LLM

张思华 12410106

#### Instruction supervised fine-tuning (SFT) training results

Training Loss Curve for unmask model:

![loss curve](./imgs/loss.png)

Training Loss Curve for mask model:

![loss curve](./imgs/loss_mask.png)

Both training settings are:
```python
python run_sft.py \
  --learning_rate 1e-5 \ # base lr with linear decay
  --num_epochs 10 \ # with early stopping
  --val_interval 20 \
  --warmup_ratio 0.05 \
  --min_lr_ratio 0.1 \
  --batch_size 4
```

#### Evaluation results of LLM (GPT OSS 20B) as a judge

for unmask model:

![alt text](./imgs/unmask.png)

for mask model:

![alt text](imgs/mask.png)