
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

# Token lengths to test
sequence_lengths = [128, 256, 512, 1024]

# Create enough tokens for the experiment
sample_text = (
    "Artificial Intelligence, machine learning, "
    "transformers and efficient computing. "
)

sample_ids = tokenizer(
    sample_text,
    return_tensors="pt"
)["input_ids"]

# Repeat text to create a long sequence
repeated_ids = sample_ids.repeat(1, 300)

print("\n========== DAY 9 ==========")

for seq_length in sequence_lengths:

    # Select exact token length
    input_ids = repeated_ids[:, :seq_length]

    # Forward pass with cache
    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            use_cache=True
        )

    cache = outputs.cache

    # Measure actual cache memory
    total_bytes = 0

    for layer in cache.layers:

        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()

    memory_mb = total_bytes / (1024 * 1024)

    print(f"\nSequence length: {seq_length}")
    print(f"Cache memory: {memory_mb:.2f} MiB")

    # Release output before next measurement
    del outputs
    del cache

print("\n===========================")
