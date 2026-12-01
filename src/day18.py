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

# Generate the original 512-position cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Memory measurement function
def calculate_memory(keys, values):

    total_bytes = 0

    for k, v in zip(keys, values):

        total_bytes += k.numel() * k.element_size()
        total_bytes += v.numel() * v.element_size()

    return total_bytes / (1024 * 1024)

# Original cache
full_keys = [layer.keys for layer in cache.layers]
full_values = [layer.values for layer in cache.layers]

full_memory = calculate_memory(full_keys, full_values)

budgets = [64, 128, 256, 512]

print("\n========== DAY 18 ==========")

print(f"\nFull cache memory: {full_memory:.2f} MiB")

for budget in budgets:

    selected_keys = []
    selected_values = []

    for layer in cache.layers:

        selected_keys.append(
            layer.keys[:, :, -budget:, :].clone()
        )

        selected_values.append(
            layer.values[:, :, -budget:, :].clone()
        )

    memory = calculate_memory(
        selected_keys,
        selected_values
    )

    reduction = (
        (full_memory - memory) / full_memory
    ) * 100

    print(f"\nBudget: {budget} positions")

    print(f"Memory: {memory:.2f} MiB")

    print(f"Memory reduction: {reduction:.2f}%")

print("\n===========================")