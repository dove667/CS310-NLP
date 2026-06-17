import os

from tokenizers import Tokenizer, decoders
from transformers import AutoTokenizer

# Load the tokenizer trained from scratch
tokenizer_from_scratch = Tokenizer.from_file("wikizh_tokenizer_from_scratch.json")
# The saved tokenizer may miss decoder config; set it explicitly for byte-level BPE.

# Original GPT-2 tokenizer from Hugging Face
tokenizer_gpt2_original = AutoTokenizer.from_pretrained("../../GPT2")

# Tokenize a sample text
text = "太阳照常升起。"
tokenids_from_scratch = tokenizer_from_scratch.encode(text).ids
tokenids_gpt2_original = tokenizer_gpt2_original.encode(text)

str_list1 = [tokenizer_from_scratch.decode([tid]) for tid in tokenids_from_scratch]
str_list2 = [tokenizer_gpt2_original.decode([tid]) for tid in tokenids_gpt2_original]

# Full-sentence decode is more reliable than decoding one token at a time
# for byte-level BPE tokenizers.
decoded_full_from_scratch = tokenizer_from_scratch.decode(tokenids_from_scratch)
decoded_full_gpt2 = tokenizer_gpt2_original.decode(tokenids_gpt2_original)

print("Trained wikizh_tokenizer:", tokenids_from_scratch, str_list1)
print("Original GPT-2 tokenizer:", tokenids_gpt2_original, str_list2)
print("Full decode (trained):", decoded_full_from_scratch)
print("Full decode (GPT-2):", decoded_full_gpt2)
print("Original text:", text)