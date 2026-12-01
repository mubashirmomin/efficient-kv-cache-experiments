
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

model.eval()

# Prepare a long input
sample_text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

sample_ids = tokenizer(
    sample_text,
    return_tensors="pt"
)["input_ids"]

input_ids = sample_ids.repeat(1, 200)[:, :512]

# Create original cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

print("\n========== DAY 11 ==========")

print("\nOriginal cache length:")
print(cache.get_seq_length())

# Save copies of original first-layer tensors
original_keys = cache.layers[0].keys.clone()
original_values = cache.layers[0].values.clone()

# Crop cache to 128 positions
cache.crop(-384)

print("\nCache length after crop:")
print(cache.get_seq_length())

# Inspect resulting first layer
cropped_keys = cache.layers[0].keys
cropped_values = cache.layers[0].values

print("\nCropped Key shape:")
print(cropped_keys.shape)

print("\nCropped Value shape:")
print(cropped_values.shape)

# Check whether retained tensors match the original first 128 positions
keys_match_first = torch.equal(
    cropped_keys,
    original_keys[:, :, :128, :]
)

values_match_first = torch.equal(
    cropped_values,
    original_values[:, :, :128, :]
)

print("\nMatches original first 128 Key positions:")
print(keys_match_first)

print("\nMatches original first 128 Value positions:")
print(values_match_first)

# Check retained memory
total_bytes = 0

for layer in cache.layers:

    total_bytes += layer.keys.numel() * layer.keys.element_size()
    total_bytes += layer.values.numel() * layer.values.element_size()

memory_mb = total_bytes / (1024 * 1024)

print(f"\nCropped cache memory: {memory_mb:.2f} MiB")

print("\n===========================")
