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

# Create cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Uniform allocation
uniform_budgets = [128] * 12

# Non-uniform allocation
layerwise_budgets = (
    [64] * 4 +
    [128] * 4 +
    [192] * 4
)

def calculate_memory(budgets):

    total_bytes = 0

    for layer, budget in zip(cache.layers, budgets):

        keys = layer.keys[:, :, -budget:, :]
        values = layer.values[:, :, -budget:, :]

        total_bytes += keys.numel() * keys.element_size()
        total_bytes += values.numel() * values.element_size()

    return total_bytes / (1024 * 1024)

uniform_memory = calculate_memory(uniform_budgets)

layerwise_memory = calculate_memory(layerwise_budgets)

print("\n========== DAY 20 ==========")

print("\nUniform allocation:")
print(uniform_budgets)

print(f"Memory: {uniform_memory:.2f} MiB")

print("\nLayer-wise allocation:")
print(layerwise_budgets)

print(f"Memory: {layerwise_memory:.2f} MiB")

print("\nMemory difference:")
print(f"{abs(uniform_memory - layerwise_memory):.2f} MiB")

print("\nSame memory:")
print(uniform_memory == layerwise_memory)

print("\n===========================")