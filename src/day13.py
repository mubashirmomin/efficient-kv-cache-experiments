import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

sample_text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

sample_ids = tokenizer(
    sample_text,
    return_tensors="pt"
)["input_ids"]

input_ids = sample_ids.repeat(1, 200)[:, :128]

# Create full cache using 128 tokens
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

print("\n========== DAY 13 ==========")

print("\nOriginal cache length:")
print(cache.get_seq_length())

# Reduce cache from 128 to 32 positions
cache.crop(-96)

print("\nCache length after reduction:")
print(cache.get_seq_length())

# Feed the next token after the retained 32 positions
next_token = input_ids[:, 32:33]

with torch.no_grad():
    cached_output = model(
        input_ids=next_token,
        cache=cache,
        use_cache=True
    )

cached_logits = cached_output.logits[:, -1, :]

# Reference: process the same 33-token sequence without cache
reference_input = input_ids[:, :33]

with torch.no_grad():
    reference_output = model(
        input_ids=reference_input,
        use_cache=False
    )

reference_logits = reference_output.logits[:, -1, :]

# Compare predictions
cached_prediction = torch.argmax(cached_logits, dim=-1)
reference_prediction = torch.argmax(reference_logits, dim=-1)

print("\nCached prediction:")
print(tokenizer.decode(cached_prediction))

print("\nReference prediction:")
print(tokenizer.decode(reference_prediction))

print("\nPredictions match:")
print(torch.equal(cached_prediction, reference_prediction))

# Compare logits
max_difference = torch.max(
    torch.abs(cached_logits - reference_logits)
).item()

print("\nMaximum logit difference:")
print(max_difference)

print("\n===========================")