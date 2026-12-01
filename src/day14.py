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

# Create full cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

print("\n========== DAY 14 ==========")

print("\nOriginal cache length:")
print(cache.get_seq_length())

# Extract the last 32 positions from each layer
recent_keys = []
recent_values = []

for layer in cache.layers:

    keys = layer.keys[:, :, -32:, :].clone()
    values = layer.values[:, :, -32:, :].clone()

    recent_keys.append(keys)
    recent_values.append(values)

print("\nRecent Key shape:")
print(recent_keys[0].shape)

print("\nRecent Value shape:")
print(recent_values[0].shape)

# Calculate storage
total_bytes = 0

for keys, values in zip(recent_keys, recent_values):

    total_bytes += keys.numel() * keys.element_size()
    total_bytes += values.numel() * values.element_size()

memory_mb = total_bytes / (1024 * 1024)

print("\nRecent cache memory:")
print(f"{memory_mb:.2f} MiB")

# Verify retained positions
original_keys = cache.layers[0].keys
original_values = cache.layers[0].values

keys_match = torch.equal(
    recent_keys[0],
    original_keys[:, :, -32:, :]
)

values_match = torch.equal(
    recent_values[0],
    original_values[:, :, -32:, :]
)

print("\nKeys match original last 32 positions:")
print(keys_match)

print("\nValues match original last 32 positions:")
print(values_match)

print("\n===========================")