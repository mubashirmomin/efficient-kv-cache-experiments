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

# Create full cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Define allocation for 12 layers
budgets = (
    [64] * 4 +
    [128] * 4 +
    [192] * 4
)

print("\n========== DAY 19 ==========")

print("\nLayer-wise allocation:")

selected_keys = []
selected_values = []

for i, layer in enumerate(cache.layers):

    budget = budgets[i]

    keys = layer.keys[:, :, -budget:, :].clone()
    values = layer.values[:, :, -budget:, :].clone()

    selected_keys.append(keys)
    selected_values.append(values)

    print(f"Layer {i + 1}: {budget} positions")

# Calculate memory
total_bytes = 0

for keys, values in zip(selected_keys, selected_values):

    total_bytes += keys.numel() * keys.element_size()
    total_bytes += values.numel() * values.element_size()

memory_mb = total_bytes / (1024 * 1024)

print("\nTotal retained positions across layers:")
print(sum(budgets))

print("\nAverage budget per layer:")
print(sum(budgets) / len(budgets))

print("\nLayer-wise cache memory:")
print(f"{memory_mb:.2f} MiB")

print("\n===========================")