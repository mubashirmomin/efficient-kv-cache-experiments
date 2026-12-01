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

# Generate cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Measure Value magnitudes
value_magnitudes = []

for layer in cache.layers:
    magnitude = layer.values.abs().mean().item()
    value_magnitudes.append(magnitude)

# Total cache budget
total_budget = 1536

# Calculate proportional allocations
total_magnitude = sum(value_magnitudes)

raw_budgets = [
    (magnitude / total_magnitude) * total_budget
    for magnitude in value_magnitudes
]

# Round allocations to multiples of 16
budgets = [
    round(budget / 16) * 16
    for budget in raw_budgets
]

# Correct rounding difference
difference = total_budget - sum(budgets)

# Adjust the layer with the largest magnitude
largest_layer = value_magnitudes.index(max(value_magnitudes))

budgets[largest_layer] += difference

# Display
print("\n========== DAY 23 ==========")

for i, budget in enumerate(budgets):
    print(
        f"Layer {i + 1:2d} | "
        f"Value magnitude: {value_magnitudes[i]:.6f} | "
        f"Allocated tokens: {budget}"
    )

print("\nTotal allocated tokens:", sum(budgets))
print("Uniform baseline:", [128] * 12)
print("Uniform total:", 128 * 12)

print("\n============================")