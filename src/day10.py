
import inspect
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

model.eval()

prompt = "Artificial Intelligence is transforming the world"

inputs = tokenizer(prompt, return_tensors="pt")

# Generate cache from prompt
with torch.no_grad():
    outputs = model(
        **inputs,
        use_cache=True
    )

cache = outputs.cache

print("\n========== DAY 10 ==========")

# 1. Cache type
print("\nCache type:")
print(type(cache))

# 2. Cache sequence length
print("\nCache sequence length:")
print(cache.get_seq_length())

# 3. Inspect first layer
layer = cache.layers[0]

print("\nFirst layer Key shape:")
print(layer.keys.shape)

print("\nFirst layer Value shape:")
print(layer.values.shape)

# 4. Inspect model configuration
print("\nModel positional limit:")
print(model.config.max_position_embeddings)

# 5. Inspect forward signature
print("\nModel forward parameters:")
print(inspect.signature(model.forward))

# 6. Inspect cache methods
print("\nCache methods:")
print([
    name for name in dir(cache)
    if not name.startswith("_")
])

print("\n===========================")
