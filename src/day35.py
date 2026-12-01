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

cache = outputs.cache

# Calculate memory
def calculate_memory(keys, values):
    total_bytes = 0

    for key, value in zip(keys, values):
        total_bytes += key.numel() * key.element_size()
        total_bytes += value.numel() * value.element_size()

    return total_bytes / (1024 * 1024)

# Extract original Key and Value tensors
original_keys = [layer.keys for layer in cache.layers]
original_values = [layer.values for layer in cache.layers]

# Strategy A: Prefix 32
prefix_keys = []
prefix_values = []

# Strategy B: Recent 32
recent_keys = []
recent_values = []

# Strategy C: First 16 + last 16
combined_keys = []
combined_values = []

for key, value in zip(original_keys, original_values):

    # Prefix
    prefix_keys.append(key[:, :, :32, :].clone())
    prefix_values.append(value[:, :, :32, :].clone())

    # Recent
    recent_keys.append(key[:, :, -32:, :].clone())
    recent_values.append(value[:, :, -32:, :].clone())

    # Early 16 + Recent 16
    combined_key = torch.cat(
        [key[:, :, :16, :], key[:, :, -16:, :]],
        dim=2
    ).clone()

    combined_value = torch.cat(
        [value[:, :, :16, :], value[:, :, -16:, :]],
        dim=2
    ).clone()

    combined_keys.append(combined_key)
    combined_values.append(combined_value)

# Measure memory
full_memory = calculate_memory(original_keys, original_values)
prefix_memory = calculate_memory(prefix_keys, prefix_values)
recent_memory = calculate_memory(recent_keys, recent_values)
combined_memory = calculate_memory(combined_keys, combined_values)

print("\n========== DAY 35 ==========")

print("\nFull cache memory:")
print(f"{full_memory:.2f} MiB")

print("\nPrefix 32 memory:")
print(f"{prefix_memory:.2f} MiB")

print("\nRecent 32 memory:")
print(f"{recent_memory:.2f} MiB")

print("\nEarly 16 + Recent 16 memory:")
print(f"{combined_memory:.2f} MiB")

print("\nPrefix first-layer shape:")
print(prefix_keys[0].shape)

print("\nRecent first-layer shape:")
print(recent_keys[0].shape)

print("\nCombined first-layer shape:")
print(combined_keys[0].shape)

print("\nPrefix memory reduction:")
print(f"{100 * (1 - prefix_memory / full_memory):.2f}%")

print("\nRecent memory reduction:")
print(f"{100 * (1 - recent_memory / full_memory):.2f}%")

print("\nCombined memory reduction:")
print(f"{100 * (1 - combined_memory / full_memory):.2f}%")

print("\n============================")