import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

sample_ids = tokenizer(
    text,
    return_tensors="pt"
)["input_ids"]

input_ids = sample_ids.repeat(1, 200)[:, :512]

# Create the full cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

print("\n========== DAY 25 ==========")

# Inspect the full cache
print("\nFull cache:")
print("Sequence length:", cache.get_seq_length())

print("First layer Key shape:")
print(cache.layers[0].keys.shape)

# Crop the cache to the last 128 positions
cache.crop(-384)

print("\nCropped cache:")
print("Sequence length:", cache.get_seq_length())

print("First layer Key shape:")
print(cache.layers[0].keys.shape)

print("\n============================")