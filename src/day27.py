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

# Build a 128-token sequence
input_ids = input_ids.repeat(1, 200)[:, :128]

# Create cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

original_length = cache.get_seq_length()

# Crop cache to 32 positions
cache.crop(-96)

cropped_length = cache.get_seq_length()

print("\n========== DAY 27 ==========")

print("\nOriginal cache length:")
print(original_length)

print("\nCropped cache length:")
print(cropped_length)

# The next token in the original sequence would be at position 128
next_position = 128

print("\nOriginal logical next position:")
print(next_position)

print("\nPosition based on cropped cache length:")
print(cropped_length)

print("\n============================")