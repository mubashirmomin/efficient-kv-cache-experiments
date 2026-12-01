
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
num_runs = 5


# Generation WITHOUT cache
def generate_without_cache(input_ids, num_tokens):

    generated = input_ids.clone()

    with torch.no_grad():

        for _ in range(num_tokens):

            outputs = model(
                input_ids=generated,
                use_cache=False
            )

            next_token = outputs.logits[:, -1, :].argmax(
                dim=-1, keepdim=True
            )

            generated = torch.cat([generated, next_token], dim=1)

    return generated


# Generation WITH cache
def generate_with_cache(input_ids, num_tokens):

    generated = input_ids.clone()

    with torch.no_grad():

        outputs = model(
            input_ids=generated,
            use_cache=True
        )

        cache = outputs.cache

        for _ in range(num_tokens):

            next_token = outputs.logits[:, -1, :].argmax(
                dim=-1, keepdim=True
            )

            generated = torch.cat([generated, next_token], dim=1)

            outputs = model(
                input_ids=next_token,
                cache=cache,
                use_cache=True
            )

            cache = outputs.cache

    return generated


# Warm-up
print("Warming up model...")

generate_without_cache(prompt_ids, num_tokens)
generate_with_cache(prompt_ids, num_tokens)

print("Warm-up completed.")


# Repeated measurements
no_cache_times = []
cache_times = []

no_cache_output = None
cache_output = None

print("\nRunning experiments...")

for run in range(num_runs):

    # Without cache
    start = time.perf_counter()

    no_cache_output = generate_without_cache(
        prompt_ids, num_tokens
    )

    no_cache_times.append(time.perf_counter() - start)

    # With cache
    start = time.perf_counter()

    cache_output = generate_with_cache(
        prompt_ids, num_tokens
    )

    cache_times.append(time.perf_counter() - start)

    print(f"Run {run + 1}/{num_runs} completed.")


# Statistics
avg_no_cache = sum(no_cache_times) / num_runs
avg_cache = sum(cache_times) / num_runs

min_no_cache = min(no_cache_times)
max_no_cache = max(no_cache_times)

min_cache = min(cache_times)
max_cache = max(cache_times)


# Token agreement
no_cache_tokens = no_cache_output[0, prompt_ids.shape[1]:]
cache_tokens = cache_output[0, prompt_ids.shape[1]:]

same_output = torch.equal(no_cache_tokens, cache_tokens)


# Results
print("\n========== DAY 8 RESULTS ==========")

print("\nWITHOUT KV CACHE")
print("Runs:", no_cache_times)
print(f"Average: {avg_no_cache:.4f} seconds")
print(f"Minimum: {min_no_cache:.4f} seconds")
print(f"Maximum: {max_no_cache:.4f} seconds")

print("\nWITH KV CACHE")
print("Runs:", cache_times)
print(f"Average: {avg_cache:.4f} seconds")
print(f"Minimum: {min_cache:.4f} seconds")
print(f"Maximum: {max_cache:.4f} seconds")

print("\nTOKEN AGREEMENT:", same_output)

if avg_cache > 0:

    speedup = avg_no_cache / avg_cache

    print(f"\nAverage speedup: {speedup:.2f}x")

print("\n===================================")
