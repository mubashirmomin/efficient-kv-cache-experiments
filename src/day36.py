import pandas as pd

# Verified storage measurements
results = [
    {
        "Experiment": "Full cache - 128",
        "Retained tokens": 128,
        "Memory (MiB)": 9.00,
        "Reduction (%)": 0.00,
        "Category": "Baseline"
    },
    {
        "Experiment": "Prefix - 32",
        "Retained tokens": 32,
        "Memory (MiB)": 2.25,
        "Reduction (%)": 75.00,
        "Category": "Retention"
    },
    {
        "Experiment": "Recent - 32",
        "Retained tokens": 32,
        "Memory (MiB)": 2.25,
        "Reduction (%)": 75.00,
        "Category": "Retention"
    },
    {
        "Experiment": "Early 16 + Recent 16",
        "Retained tokens": 32,
        "Memory (MiB)": 2.25,
        "Reduction (%)": 75.00,
        "Category": "Retention"
    },
    {
        "Experiment": "Uniform - 128/layer",
        "Retained tokens": 1536,
        "Memory (MiB)": 9.00,
        "Reduction (%)": 0.00,
        "Category": "Allocation"
    },
    {
        "Experiment": "Layer-wise simulated",
        "Retained tokens": 1536,
        "Memory (MiB)": 9.00,
        "Reduction (%)": 0.00,
        "Category": "Allocation"
    },
    {
        "Experiment": "Adaptive heuristic",
        "Retained tokens": 1536,
        "Memory (MiB)": 9.00,
        "Reduction (%)": 0.00,
        "Category": "Allocation"
    }
]

df = pd.DataFrame(results)

print("\n========== DAY 36 ==========")

print("\nConsolidated cache storage results:\n")

print(df.to_string(index=False))

print("\nAverage reduced-cache memory:")
print(df[df["Category"] == "Retention"]["Memory (MiB)"].mean())

print("\nMaximum storage reduction:")
print(df["Reduction (%)"].max())

print("\n============================")

# Save results
df.to_csv("day36_results.csv", index=False)

print("\nResults saved to day36_results.csv")