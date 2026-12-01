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

print("\n========== DAY 15 ==========")

print("\nOriginal cache length:")
print(cache.get_seq_length())

sink_tokens = 16
recent_tokens = 112

# Extract early positions and recent positions
sink_keys = []
sink_values = []

recent_keys = []
recent_values = []

for layer in cache.layers:

    # Early positions
    keys_sink = layer.keys[:, :, :sink_tokens, :].clone()
    values_sink = layer.values[:, :, :sink_tokens, :].clone()

    # Recent positions
    keys_recent = layer.keys[:, :, -recent_tokens:, :].clone()
    values_recent = layer.values[:, :, -recent_tokens:, :].clone()

    sink_keys.append(keys_sink)
    sink_values.append(values_sink)

    recent_keys.append(keys_recent)
    recent_values.append(values_recent)

# Calculate memory
total_bytes = 0

for i in range(len(cache.layers)):

    total_bytes += sink_keys[i].numel() * sink_keys[i].element_size()
    total_bytes += sink_values[i].numel() * sink_values[i].element_size()

    total_bytes += recent_keys[i].numel() * recent_keys[i].element_size()
    total_bytes += recent_values[i].numel() * recent_values[i].element_size()

memory_mb = total_bytes / (1024 * 1024)

print("\nSelected early Key shape:")
print(sink_keys[0].shape)

print("\nSelected recent Key shape:")
print(recent_keys[0].shape)

print("\nTotal retained positions:")
print(sink_tokens + recent_tokens)

print("\nSelected cache memory:")
print(f"{memory_mb:.2f} MiB")

# Verify the early positions
sink_match = torch.equal(
    sink_keys[0],
    cache.layers[0].keys[:, :, :sink_tokens, :]
)

# Verify the recent positions
recent_match = torch.equal(
    recent_keys[0],
    cache.layers[0].keys[:, :, -recent_tokens:, :]
)

print("\nEarly positions verified:")
print(sink_match)

print("\nRecent positions verified:")
print(recent_match)

print("\n===========================")