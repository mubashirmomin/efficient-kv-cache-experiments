import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

# Create a sufficiently long sample of text
sample_text = (
    "Artificial intelligence and machine learning "
    "are transforming the world through technology. "
) * 200

token_ids = tokenizer(sample_text, return_tensors="pt")["input_ids"]

sequence_lengths = [32, 128, 512]

print("\n--- KV Cache Memory Experiment ---")

for length in sequence_lengths:

    inputs = {"input_ids": token_ids[:, :length]}

    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)

    cache = outputs.cache

    total_bytes = 0

    for layer in cache.layers:
        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()

    memory_mb = total_bytes / (1024 * 1024)

    print(f"\nSequence length: {length}")
    print(f"Cache memory: {memory_mb:.4f} MB")
    print(f"Cache memory: {total_bytes} bytes")