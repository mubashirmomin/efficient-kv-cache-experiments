import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "gpt2"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load GPT-2
model = AutoModelForCausalLM.from_pretrained(model_name)

print("Model loaded successfully!")

print("Number of parameters:", sum(p.numel() for p in model.parameters()))
print("Transformer layers:", model.config.n_layer)
print("Attention heads:", model.config.n_head)
print("Hidden dimension:", model.config.n_embd)

# Test text generation

prompt = "Artificial Intelligence is"

inputs = tokenizer(prompt, return_tensors="pt")

output = model.generate(
    **inputs,
    max_new_tokens=30
)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

print("\nGenerated text:")
print(generated_text)
