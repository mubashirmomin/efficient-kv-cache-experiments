import torch
import matplotlib.pyplot as plt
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

# Generate KV cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Measure average absolute Key and Value magnitudes
key_magnitudes = []
value_magnitudes = []

for layer in cache.layers:

    key_magnitude = layer.keys.abs().mean().item()
    value_magnitude = layer.values.abs().mean().item()

    key_magnitudes.append(key_magnitude)
    value_magnitudes.append(value_magnitude)

# Display results
print("\n========== DAY 22 ==========")

for i in range(12):

    print(
        f"Layer {i + 1:2d} | "
        f"Key magnitude: {key_magnitudes[i]:.6f} | "
        f"Value magnitude: {value_magnitudes[i]:.6f}"
    )

print("\n============================")

# Visualize
layers = list(range(1, 13))

plt.figure(figsize=(10, 5))

plt.plot(
    layers,
    key_magnitudes,
    marker="o",
    label="Key Magnitude"
)

plt.plot(
    layers,
    value_magnitudes,
    marker="o",
    label="Value Magnitude"
)

plt.xlabel("Transformer Layer")
plt.ylabel("Mean Absolute Magnitude")
plt.title("Key and Value Magnitudes Across Transformer Layers")

plt.xticks(layers)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("day22.png")
plt.show()