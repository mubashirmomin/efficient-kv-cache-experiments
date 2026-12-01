import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "Artificial Intelligence, machine learning, transformers and efficient computing."

input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
input_ids = input_ids.repeat(1, 200)[:, :128]

# Build original cache
with torch.no_grad():
    outputs = model(input_ids=input_ids, use_cache=True)

original_cache = outputs.cache

# Create two separate caches for fair comparison
cache_a = original_cache
cache_b = original_cache

cache_a.crop(-96)

# Rebuild a fresh cache for Test B
with torch.no_grad():
    outputs_b = model(input_ids=input_ids, use_cache=True)

cache_b = outputs_b.cache
cache_b.crop(-96)

# Crop both to 32 positions
cache_a.crop(-96)
cache_b.crop(-96)

next_token = input_ids[:, -1:]

# Test A: Automatic position
with torch.no_grad():
    output_a = model(
        input_ids=next_token,
        cache=cache_a,
        use_cache=True
    )

# Test B: Explicit position 128
position_ids = torch.tensor([[128]])

with torch.no_grad():
    output_b = model(
        input_ids=next_token,
        cache=cache_b,
        position_ids=position_ids,
        use_cache=True
    )

prediction_a = output_a.logits[:, -1, :]
prediction_b = output_b.logits[:, -1, :]

max_difference = torch.max(
    torch.abs(prediction_a - prediction_b)
).item()

token_a = torch.argmax(prediction_a, dim=-1)
token_b = torch.argmax(prediction_b, dim=-1)

print("\n========== DAY 29 ==========")

print("\nAutomatic position prediction:")
print(tokenizer.decode(token_a))

print("\nExplicit position 128 prediction:")
print(tokenizer.decode(token_b))

print("\nMaximum logit difference:")
print(max_difference)

print("\nPredictions match:")
print(torch.equal(token_a, token_b))

print("\n============================")