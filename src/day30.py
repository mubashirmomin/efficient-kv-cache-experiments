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

# Full 129-token reference
with torch.no_grad():
    reference = model(input_ids=input_ids)

reference_logits = reference.logits[:, -1, :]

# Build a cache from the first 128 tokens
with torch.no_grad():
    prefix_output = model(input_ids=prefix, use_cache=True)

# Test A: Full cache (128 entries)
cache_a = prefix_output.cache

with torch.no_grad():
    output_a = model(
        input_ids=next_token,
        cache=cache_a,
        use_cache=True
    )

logits_a = output_a.logits[:, -1, :]

# Build a fresh cache for Test B
with torch.no_grad():
    prefix_output_b = model(input_ids=prefix, use_cache=True)

cache_b = prefix_output_b.cache
cache_b.crop(-96)

# Test B: Cropped cache, automatic position
with torch.no_grad():
    output_b = model(
        input_ids=next_token,
        cache=cache_b,
        use_cache=True
    )

logits_b = output_b.logits[:, -1, :]

# Build a fresh cache for Test C
with torch.no_grad():
    prefix_output_c = model(input_ids=prefix, use_cache=True)

cache_c = prefix_output_c.cache
cache_c.crop(-96)

# Test C: Cropped cache, explicit position 128
position_ids = torch.tensor([[128]])

with torch.no_grad():
    output_c = model(
        input_ids=next_token,
        cache=cache_c,
        position_ids=position_ids,
        use_cache=True
    )

logits_c = output_c.logits[:, -1, :]

# Compare predictions
pred_a = torch.argmax(logits_a, dim=-1)
pred_b = torch.argmax(logits_b, dim=-1)
pred_c = torch.argmax(logits_c, dim=-1)
pred_reference = torch.argmax(reference_logits, dim=-1)

print("\n========== DAY 30 ==========")

print("\nReference prediction:")
print(tokenizer.decode(pred_reference))

print("\nFull cache prediction:")
print(tokenizer.decode(pred_a))

print("\nCropped automatic prediction:")
print(tokenizer.decode(pred_b))

print("\nCropped explicit position 128 prediction:")
print(tokenizer.decode(pred_c))

print("\nFull cache matches reference:")
print(torch.equal(pred_a, pred_reference))

print("\nCropped automatic matches reference:")
print(torch.equal(pred_b, pred_reference))

print("\nCropped explicit matches reference:")
print(torch.equal(pred_c, pred_reference))

print("\nLogit difference (full cache vs reference):")
print(torch.max(torch.abs(logits_a - reference_logits)).item())

print("\nLogit difference (cropped automatic vs reference):")
print(torch.max(torch.abs(logits_b - reference_logits)).item())

print("\nLogit difference (cropped explicit vs reference):")
print(torch.max(torch.abs(logits_c - reference_logits)).item())

print("\n============================")