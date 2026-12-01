import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = "Artificial Intelligence is transforming"

inputs = tokenizer(prompt, return_tensors="pt")

# Ask the model to return its KV cache
with torch.no_grad():
    outputs = model(**inputs, use_cache=True)

cache = outputs.past_key_values

# Access the first Transformer layer
layer = cache.layers[0]

keys = layer.keys
values = layer.values

print("\n--- KV Cache Inspection ---")
print("Cache type:", type(cache))
print("Number of layers in cache:", len(cache.layers))

print("\nFirst layer:")
print("Key tensor shape:", keys.shape)
print("Value tensor shape:", values.shape)

print("\nTotal cached tokens:", keys.shape[2])
print("Attention heads:", keys.shape[1])
print("Head dimension:", keys.shape[3])