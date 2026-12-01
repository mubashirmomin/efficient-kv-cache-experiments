import matplotlib.pyplot as plt

# Uniform allocation
uniform = [128] * 12

# Layer-wise allocation
layerwise = (
    [64] * 4 +
    [128] * 4 +
    [192] * 4
)

layers = list(range(1, 13))

plt.figure(figsize=(10, 5))

plt.plot(
    layers,
    uniform,
    marker="o",
    label="Uniform Allocation"
)

plt.plot(
    layers,
    layerwise,
    marker="o",
    label="Layer-wise Allocation"
)

plt.xlabel("Transformer Layer")
plt.ylabel("Allocated Cache Tokens")
plt.title("Uniform vs Layer-wise KV Cache Allocation")

plt.xticks(layers)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("day21.png")

plt.show()