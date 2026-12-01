import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "Artificial Intelligence, machine learning, transformers and efficient computing."

input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
input_ids = input_ids.repeat(1, 200)[:, :136]

# Full reference
with torch.no_grad():
    reference = model(input_ids=input_ids)

reference_logits = reference.logits

# Retain the first 32 tokens
retained_tokens = input_ids[:, :32]

with torch.no_grad():
    reduced_prefill = model(
        input_ids=retained_tokens,
        use_cache=True
    )

cache = reduced_prefill.cache

predictions = []
logit_differences = []

# Process 8 continuation tokens
for i in range(128, 136):

    token = input_ids[:, i:i+1]

    position_ids = torch.tensor([[i]])

    attention_mask = torch.ones(
        (1, cache.get_seq_length() + 1),
        dtype=torch.long
    )

    with torch.no_grad():
        output = model(
            input_ids=token,
            cache=cache,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=True
        )

    cache = output.cache

    reduced_logits = output.logits[:, -1, :]

    # Full reference predicts the token after position i
    full_logits = reference_logits[:, i, :]

    full_prediction = torch.argmax(full_logits, dim=-1)
    reduced_prediction = torch.argmax(reduced_logits, dim=-1)

    predictions.append(
    torch.equal(full_prediction, reduced_prediction)
)

    logit_differences.append(
        torch.max(
            torch.abs(full_logits - reduced_logits)
        ).item()
    )

print("\n========== DAY 34 ==========")

print("\nTop-1 agreement per step:")
print(predictions)

print("\nNumber of matching predictions:")
print(sum(predictions))

print("\nTotal prediction steps:")
print(len(predictions))

print("\nAverage maximum logit difference:")
print(sum(logit_differences) / len(logit_differences))

print("\nFinal cache length:")
print(cache.get_seq_length())

print("\n============================")