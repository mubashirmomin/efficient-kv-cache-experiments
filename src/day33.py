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

# Select the first 32 tokens directly
retained_tokens = prefix[:, :32]

# Build cache from only the retained tokens
with torch.no_grad():
    reduced_prefill = model(
        input_ids=retained_tokens,
        use_cache=True
    )

reduced_cache = reduced_prefill.cache

# Original position of token 129 is position 128
position_ids = torch.tensor([[128]])

# Attention mask covers 32 cached tokens + 1 query token
attention_mask = torch.ones((1, 33), dtype=torch.long)

# Process the next token
with torch.no_grad():
    reduced_output = model(
        input_ids=next_token,
        cache=reduced_cache,
        position_ids=position_ids,
        attention_mask=attention_mask,
        use_cache=True
    )

reduced_logits = reduced_output.logits[:, -1, :]

reference_token = torch.argmax(reference_logits, dim=-1)
reduced_token = torch.argmax(reduced_logits, dim=-1)

print("\n========== DAY 33 ==========")

print("\nReference prediction:")
print(tokenizer.decode(reference_token))

print("\nReduced-context prediction:")
print(tokenizer.decode(reduced_token))

print("\nReference token ID:")
print(reference_token.item())

print("\nReduced token ID:")
print(reduced_token.item())

print("\nPredictions match:")
print(torch.equal(reference_token, reduced_token))

print("\nMaximum logit difference:")
print(torch.max(torch.abs(reference_logits - reduced_logits)).item())

print("\nCache length:")
print(reduced_output.cache.get_seq_length())

print("\n============================")