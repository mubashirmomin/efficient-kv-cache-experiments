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

# Tokenize and limit input to 512 tokens
input_ids = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=512
)["input_ids"]

with torch.no_grad():
    outputs = model(input_ids=input_ids, use_cache=True)

cache = outputs.cache

sink_tokens = 16
recent_tokens = 112


def calculate_memory(tensors):

    total_bytes = 0

    for keys, values in tensors:
        total_bytes += keys.numel() * keys.element_size()
        total_bytes += values.numel() * values.element_size()

    return total_bytes / (1024 * 1024)


full_cache = [
    (layer.keys, layer.values)
    for layer in cache.layers
]

recent_cache = []
sink_recent_cache = []

for layer in cache.layers:

    keys = layer.keys
    values = layer.values

    # Recent-only strategy
    recent_keys = keys[:, :, -128:, :].clone()
    recent_values = values[:, :, -128:, :].clone()

    recent_cache.append((recent_keys, recent_values))

    # Sink + Recent strategy
    sink_keys = keys[:, :, :sink_tokens, :]
    sink_values = values[:, :, :sink_tokens, :]

    last_keys = keys[:, :, -recent_tokens:, :]
    last_values = values[:, :, -recent_tokens:, :]

    combined_keys = torch.cat(
        [sink_keys, last_keys], dim=2
    ).clone()

    combined_values = torch.cat(
        [sink_values, last_values], dim=2
    ).clone()

    sink_recent_cache.append(
        (combined_keys, combined_values)
    )


full_memory = calculate_memory(full_cache)
recent_memory = calculate_memory(recent_cache)
sink_recent_memory = calculate_memory(sink_recent_cache)

print("\n--- Sink + Recent Experiment ---")

print("Original tokens:", input_ids.shape[1])
print("Sink tokens:", sink_tokens)
print("Recent tokens:", recent_tokens)
print("Total retained:", sink_tokens + recent_tokens)

print(f"\nFull cache: {full_memory:.2f} MiB")
print(f"Recent-only: {recent_memory:.2f} MiB")
print(f"Sink + Recent: {sink_recent_memory:.2f} MiB")