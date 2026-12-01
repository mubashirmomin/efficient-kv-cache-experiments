import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

text = (
    "Artificial intelligence is transforming technology, "
    "science, education, medicine and many other fields. "
) * 100

token_ids = tokenizer(text, return_tensors="pt")["input_ids"]

# Use exactly 512 tokens
input_ids = token_ids[:, :512]

with torch.no_grad():
    outputs = model(input_ids=input_ids, use_cache=True)

full_cache = outputs.cache

# Keep only the most recent 128 positions
recent_tokens = 128

reduced_cache = []

for layer in full_cache.layers:

    recent_keys = layer.keys[:, :, -recent_tokens:, :].clone()
    recent_values = layer.values[:, :, -recent_tokens:, :].clone()

    reduced_cache.append((recent_keys, recent_values))


def calculate_memory(cache):

    total_bytes = 0

    for keys, values in cache:

        total_bytes += keys.numel() * keys.element_size()
        total_bytes += values.numel() * values.element_size()

    return total_bytes / (1024 * 1024)


# Convert full cache into the same format for measurement
full_cache_tensors = [
    (layer.keys, layer.values)
    for layer in full_cache.layers
]

full_memory = calculate_memory(full_cache_tensors)
reduced_memory = calculate_memory(reduced_cache)

print("\n--- Recent Token Cache Experiment ---")

print("Original tokens:", input_ids.shape[1])
print("Retained tokens:", recent_tokens)

print(f"\nFull cache memory: {full_memory:.2f} MiB")
print(f"Reduced cache memory: {reduced_memory:.2f} MiB")

reduction = (1 - reduced_memory / full_memory) * 100

print(f"Memory reduction: {reduction:.2f}%")