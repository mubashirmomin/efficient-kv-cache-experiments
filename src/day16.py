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

input_ids = sample_ids.repeat(1, 200)[:, :512]

# Create original cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Function to measure cache memory
def calculate_memory(keys, values):

    total_bytes = 0

    for k, v in zip(keys, values):

        total_bytes += k.numel() * k.element_size()
        total_bytes += v.numel() * v.element_size()

    return total_bytes / (1024 * 1024)

# Full cache
full_keys = []
full_values = []

# Prefix 128
prefix_keys = []
prefix_values = []

# Recent 128
recent_keys = []
recent_values = []

# Early 16 + Recent 112
combined_keys = []
combined_values = []

for layer in cache.layers:

    full_keys.append(layer.keys)
    full_values.append(layer.values)

    prefix_keys.append(
        layer.keys[:, :, :128, :].clone()
    )

    prefix_values.append(
        layer.values[:, :, :128, :].clone()
    )

    recent_keys.append(
        layer.keys[:, :, -128:, :].clone()
    )

    recent_values.append(
        layer.values[:, :, -128:, :].clone()
    )

    early_k = layer.keys[:, :, :16, :]
    early_v = layer.values[:, :, :16, :]

    recent_k = layer.keys[:, :, -112:, :]
    recent_v = layer.values[:, :, -112:, :]

    combined_keys.append(
        torch.cat([early_k, recent_k], dim=2).clone()
    )

    combined_values.append(
        torch.cat([early_v, recent_v], dim=2).clone()
    )

# Calculate memory
full_memory = calculate_memory(full_keys, full_values)

prefix_memory = calculate_memory(
    prefix_keys, prefix_values
)

recent_memory = calculate_memory(
    recent_keys, recent_values
)

combined_memory = calculate_memory(
    combined_keys, combined_values
)

print("\n========== DAY 16 ==========")

print("\nFull cache:")
print(f"{full_memory:.2f} MiB")

print("\nPrefix-128:")
print(f"{prefix_memory:.2f} MiB")

print("\nRecent-128:")
print(f"{recent_memory:.2f} MiB")

print("\nEarly-16 + Recent-112:")
print(f"{combined_memory:.2f} MiB")

print("\n===========================")