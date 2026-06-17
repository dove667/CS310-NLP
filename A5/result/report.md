# CS310 Natural Language Processing 
## Assignment 5: DPO for LLM Human Alignment

张思华 12410106 

I run the dpo training based on the sft model `gpt2-355M-sft-instruction-mask1.pth` for 3 epoch on `instruction-data-with-preference.json` dataset. It takes about 2 minutes on a NVIDIA 4090 GPU, each epoch contains 120 steps. Training process is logged every 10 steps, as shown below. Model checkpoints are saved after each epoch.

![loss](loss_plot.png)
![reward margin](reward_margin_plot.png)

As we can see, validation dpo loss decreases steadily and validation reward margin increases steadily, though the metrics on training data are kind of oscillating, the overall trend is still improving.

Then I generate responses on the AlpacaEval dataset `alpaca_eval.json` and run the evaluation process for the 3 model checkpoints. The evaluation results are as follows:

`gpt2-355M-mask-dpo-epoch1.pth`

![alt text](win1.png)

`gpt2-355M-mask-dpo-epoch2.pth`

![alt text](win2.png)

`gpt2-355M-mask-dpo-epoch3.pth`

![alt text](win3.png)

It turns out that the `gpt2-355M-mask-dpo-epoch1.pth` and `gpt2-355M-mask-dpo-epoch2.pth` are more preferred than the original `gpt2-355M-sft-instruction-mask1.pth` model, while `gpt2-355M-mask-dpo-epoch3.pth` is less preferred.

The submitted `model_outputs.json` is just the outputs of the `gpt2-355M-mask-dpo-epoch1.pth` model, which has the best evaluation results.

By inspecting the generated responses, I find that the dpo model learns to generate highly repetitive responses for some entries, like 

```
{
    "dataset": "helpful_base",
    "instruction": "What are the names of some famous actors that started their careers on Broadway?",
    "output": "The names of some famous actors that started their careers on Broadway
         were:\n\n1. William Holden\n2. William Holden\n3. William Holden\n4. 
         William Holden\n5. William Holden\n6. William Holden\n7. 
         William Holden\n8. William Holden\n9. William Holden\n10. 
         William Holden",
    "generator": "gpt2-355M-mask-dpo-epoch1.pth"
  },
```

and this phenomenon becomes more severe in later epochs, which may explain the worse evaluation results.

This means that the dpo training introduces some bias and gives a chance of 'reward hacking' to the model, which is a common problem in reinforcement learning. Greedy decoding strategy further exacerbates this problem.

In terms of implementation, I make some modifications on the original code. First is the compute_logprobs function, which calculates the average log probabilities per token. I modify it to calculate the sum of log probas instead, which is more consistent with the original DPO paper. Experiments also show that this modification leads to better preference alignment results.

```
if selection_mask is not None:
    mask = selection_mask[:, 1:].clone().float()
    selected_log_probs = selected_log_probs * mask
    seq_log_prob = selected_log_probs.sum(-1) 
    # 不是优化平均 token 概率，是序列的总 log 概率
    return seq_log_prob
else:
    return selected_log_probs.sum(-1)
```

Second is the prompt masking strategy in PreferenceDataset and custom_collate_fn. Original implementation introduces 4 '\n' before '### Response:\n{response}', i.e. '\n\n\n\n### Response:\n{response}', whose token id is [628, 198, 198, 21017, 18261, 25, 198] after encoded by gpt2 tokenizer. The length of the common prefix is 7 for both chosen and rejected responses. I remove 2 redundant '\n' (which leads to 6 tokens), mask them all and only calculate log probas for the real model generated response.

```
if mask_prompt_tokens:
    mask[: prompt.shape[0] + 6] = False
```
