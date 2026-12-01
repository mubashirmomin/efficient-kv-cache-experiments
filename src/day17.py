full_memory = 36.00

strategies = {
    "Prefix-128": 9.00,
    "Recent-128": 9.00,
    "Early-16 + Recent-112": 9.00
}

print("\n========== DAY 17 ==========")

for name, memory in strategies.items():

    memory_saved = full_memory - memory

    retained_percentage = (memory / full_memory) * 100

    reduction_percentage = (memory_saved / full_memory) * 100

    print(f"\nStrategy: {name}")

    print(f"Memory: {memory:.2f} MiB")

    print(f"Memory saved: {memory_saved:.2f} MiB")

    print(f"Memory retained: {retained_percentage:.2f}%")

    print(f"Memory reduction: {reduction_percentage:.2f}%")

print("\n===========================")