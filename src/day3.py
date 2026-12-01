import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

prompts = [
    "Artificial Intelligence",
    "Artificial Intelligence is transforming",
    "Artificial Intelligence is transforming the world through technology"
]

print("\n--- KV Cache Growth Experiment ---")

for prompt in prompts:

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)

    cache = outputs.past_key_values

    tokens = inputs["input_ids"].shape[1]
    keys = cache.layers[0].keys

    print("\nPrompt:", prompt)
    print("Tokens processed:", tokens)
    print("Key tensor shape:", keys.shape)
    print("Cached sequence length:", keys.shape[2])