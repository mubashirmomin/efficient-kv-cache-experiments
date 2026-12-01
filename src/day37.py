import matplotlib.pyplot as plt

# Experiment results
strategies = [
    "Full Cache",
    "Prefix 32",
    "Recent 32",
    "Early 16 + Recent 16"
]

memory = [9.00, 2.25, 2.25, 2.25]
reduction = [0, 75, 75, 75]

# Graph 1: Memory comparison
plt.figure(figsize=(9, 5))

plt.bar(strategies, memory)

plt.title("KV Cache Memory Comparison")
plt.xlabel("Cache Strategy")
plt.ylabel("Memory (MiB)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("day37_memory_comparison.png", dpi=300)
plt.show()

# Graph 2: Memory reduction
plt.figure(figsize=(9, 5))

plt.bar(strategies, reduction)

plt.title("KV Cache Memory Reduction")
plt.xlabel("Cache Strategy")
plt.ylabel("Memory Reduction (%)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("day37_memory_reduction.png", dpi=300)
plt.show()

print("Graphs saved successfully!")