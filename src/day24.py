import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

# Sample text
sample_text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

sample_ids = tokenizer(
    sample_text,
    return_tensors="pt"
)["input_ids"]

input_ids = sample_ids.repeat(1, 200)[:, :512]

# Generate full cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Uniform allocation
uniform_budgets = [128] * 12

# Adaptive allocation from Day 23
adaptive_budgets = [
    48, 80, 80, 80,
    96, 144, 144, 144,
    144, 160, 160, 256
]

# Extract and measure actual tensors
def extract_cache(budgets):

    reduced_layers = []
    total_bytes = 0

    for layer, budget in zip(cache.layers, budgets):

        keys = layer.keys[:, :, -budget:, :].clone()
        values = layer.values[:, :, -budget:, :].clone()

        reduced_layers.append((keys, values))

        total_bytes += keys.numel() * keys.element_size()
        total_bytes += values.numel() * values.element_size()

    memory_mb = total_bytes / (1024 * 1024)

    return reduced_layers, memory_mb


uniform_cache, uniform_memory = extract_cache(uniform_budgets)

adaptive_cache, adaptive_memory = extract_cache(adaptive_budgets)

# Display results
print("\n========== DAY 24 ==========")

print("\nUniform allocation:")
print(uniform_budgets)
print(f"Memory: {uniform_memory:.2f} MiB")

print("\nAdaptive allocation:")
print(adaptive_budgets)
print(f"Memory: {adaptive_memory:.2f} MiB")

print("\nLayer-wise Key shapes:")

for i, (keys, values) in enumerate(adaptive_cache):

    print(
        f"Layer {i + 1:2d} | "
        f"Key: {keys.shape} | "
        f"Value: {values.shape}"
    )

print("\nTotal allocated tokens:", sum(adaptive_budgets))

print("\nMemory difference:")
print(f"{abs(uniform_memory - adaptive_memory):.2f} MiB")

print("\nSame memory:")
print(uniform_memory == adaptive_memory)

print("\n============================")