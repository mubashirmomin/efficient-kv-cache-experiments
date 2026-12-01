
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

prompt = "Artificial Intelligence is transforming the world because"

inputs = tokenizer(prompt, return_tensors="pt")
prompt_ids = inputs["input_ids"]

num_tokens = 20


# Experiment A: Generation WITHOUT KV cache
def generate_without_cache(input_ids, num_tokens):

    generated = input_ids.clone()

    start = time.perf_counter()

    with torch.no_grad():

        for _ in range(num_tokens):

            outputs = model(
                input_ids=generated,
                use_cache=False
            )

            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

    elapsed = time.perf_counter() - start

    return generated, elapsed


# Experiment B: Generation WITH KV cache
def generate_with_cache(input_ids, num_tokens):

    generated = input_ids.clone()

    start = time.perf_counter()

    with torch.no_grad():

        outputs = model(
            input_ids=generated,
            use_cache=True
        )

        cache = outputs.cache

        for _ in range(num_tokens):

            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            outputs = model(
                input_ids=next_token,
                past_key_values=cache,
                use_cache=True
            )

            cache = outputs.cache

    elapsed = time.perf_counter() - start

    return generated, elapsed


# Run experiments
no_cache_output, no_cache_time = generate_without_cache(
    prompt_ids, num_tokens
)

cache_output, cache_time = generate_with_cache(
    prompt_ids, num_tokens
)


# Compare outputs
no_cache_tokens = no_cache_output[0, prompt_ids.shape[1]:]
cache_tokens = cache_output[0, prompt_ids.shape[1]:]

same_output = torch.equal(no_cache_tokens, cache_tokens)


# Display results
print("\n========== DAY 7 RESULTS ==========")

print("\nPrompt:")
print(prompt)

print("\nGenerated WITHOUT cache:")
print(tokenizer.decode(no_cache_tokens))

print("\nGenerated WITH cache:")
print(tokenizer.decode(cache_tokens))

print("\nToken agreement:", same_output)

print(f"\nWithout cache time: {no_cache_time:.4f} seconds")
print(f"With cache time:    {cache_time:.4f} seconds")

if cache_time > 0:
    speedup = no_cache_time / cache_time
    print(f"Speedup ratio:      {speedup:.2f}x")

print("\n===================================")
