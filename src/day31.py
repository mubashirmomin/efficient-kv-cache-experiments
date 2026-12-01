import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "Artificial Intelligence, machine learning, transformers and efficient computing."

input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
input_ids = input_ids.repeat(1, 200)[:, :129]

prefix = input_ids[:, :128]
next_token = input_ids[:, 128:129]

# Full reference
with torch.no_grad():
    reference = model(input_ids=input_ids)

reference_logits = reference.logits[:, -1, :]

# Full 128-token cache
with torch.no_grad():
    full_cache_output = model(
        input_ids=prefix,
        use_cache=True
    )

full_cache = full_cache_output.cache

# Baseline continuation using all 128 positions
with torch.no_grad():
    full_output = model(
        input_ids=next_token,
        cache=full_cache,
        use_cache=True
    )

full_logits = full_output.logits[:, -1, :]

# Build a fresh cache for the reduced experiment
with torch.no_grad():
    reduced_output = model(
        input_ids=prefix,
        use_cache=True
    )

reduced_cache = reduced_output.cache

# Retain the first 32 positions
reduced_cache.crop(-96)

# Explicitly supply position 128 for the next token
position_ids = torch.tensor([[128]])

with torch.no_grad():
    cropped_output = model(
        input_ids=next_token,
        cache=reduced_cache,
        position_ids=position_ids,
        use_cache=True
    )

cropped_logits = cropped_output.logits[:, -1, :]

# Predictions
reference_token = torch.argmax(reference_logits, dim=-1)
full_token = torch.argmax(full_logits, dim=-1)
cropped_token = torch.argmax(cropped_logits, dim=-1)

print("\n========== DAY 31 ==========")

print("\nReference prediction:")
print(tokenizer.decode(reference_token))

print("\nFull-cache prediction:")
print(tokenizer.decode(full_token))

print("\nCropped-cache prediction:")
print(tokenizer.decode(cropped_token))

print("\nFull-cache max logit difference:")
print(torch.max(torch.abs(full_logits - reference_logits)).item())

print("\nCropped-cache max logit difference:")
print(torch.max(torch.abs(cropped_logits - reference_logits)).item())

print("\nFull cache matches reference:")
print(torch.equal(full_token, reference_token))

print("\nCropped cache matches reference:")
print(torch.equal(cropped_token, reference_token))

print("\n============================")