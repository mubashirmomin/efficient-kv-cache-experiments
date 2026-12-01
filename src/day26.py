import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

input_ids = tokenizer(
    text,
    return_tensors="pt"
)["input_ids"]

# Split into prefix and next token
prefix = input_ids[:, :-1]
next_token = input_ids[:, -1:]

# Build cache from prefix only
with torch.no_grad():
    outputs = model(
        input_ids=prefix,
        use_cache=True
    )

cache = outputs.cache

initial_cache_length = cache.get_seq_length()

# Feed the next token into the existing cache
with torch.no_grad():
    cached_outputs = model(
        input_ids=next_token,
        cache=cache,
        use_cache=True
    )

final_cache_length = cached_outputs.cache.get_seq_length()

# Reference: process the entire sequence without caching
with torch.no_grad():
    reference_outputs = model(
        input_ids=input_ids,
        use_cache=False
    )

# Compare next-token predictions after the entire sequence
cached_prediction = (
    cached_outputs.logits[:, -1, :].argmax(dim=-1)
)

reference_prediction = (
    reference_outputs.logits[:, -1, :].argmax(dim=-1)
)

# Compare logits
max_logit_difference = (
    cached_outputs.logits[:, -1, :]
    - reference_outputs.logits[:, -1, :]
).abs().max().item()

print("\n========== DAY 26 ==========")

print("\nInitial cache length:")
print(initial_cache_length)

print("\nCache length after continuation:")
print(final_cache_length)

print("\nCached prediction:")
print(tokenizer.decode(cached_prediction))

print("\nReference prediction:")
print(tokenizer.decode(reference_prediction))

print("\nPredictions match:")
print(torch.equal(cached_prediction, reference_prediction))

print("\nMaximum logit difference:")
print(max_logit_difference)

print("\n============================")