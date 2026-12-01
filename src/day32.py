import inspect
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "Artificial Intelligence, machine learning, transformers and efficient computing."

input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
input_ids = input_ids.repeat(1, 200)[:, :128]

# Build cache
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        use_cache=True
    )

cache = outputs.cache

# Inspect original cache
print("\n========== DAY 32 ==========")

print("\nCache class:")
print(type(cache))

print("\nOriginal cache length:")
print(cache.get_seq_length())

print("\nOriginal first-layer key shape:")
print(cache.layers[0].keys.shape)

print("\nOriginal first-layer value shape:")
print(cache.layers[0].values.shape)

# Crop cache
cache.crop(-96)

print("\nCropped cache length:")
print(cache.get_seq_length())

print("\nCropped first-layer key shape:")
print(cache.layers[0].keys.shape)

print("\nCropped first-layer value shape:")
print(cache.layers[0].values.shape)

# Inspect cache methods
print("\nCache mask-size method:")
print(inspect.signature(cache.get_mask_sizes))

print("\nCache position method:")
print(inspect.signature(cache.get_seq_length))

print("\nCrop method:")
print(inspect.signature(cache.crop))

# Inspect model forward signature
print("\nModel forward signature:")
print(inspect.signature(model.forward))

print("\n============================")