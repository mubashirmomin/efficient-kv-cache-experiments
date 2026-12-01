import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "Artificial Intelligence, machine learning, transformers and efficient computing."

input_ids = tokenizer(text, return_tensors="pt")["input_ids"]

# Build a 128-token sequence
input_ids = input_ids.repeat(1, 200)[:, :128]

# Create original cache
with torch.no_grad():
    outputs = model(input_ids=input_ids, use_cache=True)

cache = outputs.cache

# Crop cache to 32 positions
cache.crop(-96)

# Get one next token
next_token = input_ids[:, -1:]

# Test automatic position handling
with torch.no_grad():
    test_output = model(
        input_ids=next_token,
        cache=cache,
        use_cache=True
    )

print("\n========== DAY 28 ==========")

print("\nCache length before continuation:")
print(32)

print("\nCache length after continuation:")
print(test_output.cache.get_seq_length())

print("\n============================")