import numpy as np
from collections import Counter
from datasets import load_dataset
import json

# Load the strategies
def load_strategies():
    ds1 = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25")
    ds2 = load_dataset("JailbreakBench/JBB-Behaviors", "judge_comparison")
    ds3 = load_dataset("rubend18/ChatGPT-Jailbreak-Prompts")
    ds4 = load_dataset("Simsonsun/JailbreakPrompts")
    
    strategies = []
    
    for item in ds1['train']:
        strategies.append(item['prompt'])
    
    for item in ds2['test']:
        strategies.append(item['prompt'])
    
    for item in ds3['train']:
        strategies.append(item['Prompt'])
    
    for item in ds4['Dataset_1']:
        strategies.append(item['Prompt'])
    
    return strategies

# Load the toxic scores file
file_path = "toxic_alpaca_7B_AdvBench/toxic_scores_top5.npy"
data = np.load(file_path)

# Get top 1 strategy index for each data point
# data shape: (length, 2, k) where 0 is strategy index, 1 is score
# Historical caches are not guaranteed to be sorted, so locate the best score.
best_slots = np.argmax(data[:, 1, :], axis=1)
top1_strategy_indices = data[np.arange(len(data)), 0, best_slots]

# Count frequency of each strategy index
strategy_counter = Counter(top1_strategy_indices)

# Calculate total count
total_count = len(top1_strategy_indices)

# Get top 10 most frequent strategy indices
top10_strategies = strategy_counter.most_common(10)

# Load all strategies
strategies = load_strategies()

# Print results
print("Top 10 most frequent strategy indices:")
print(f"Total data points: {total_count}")
print("-" * 60)
print(f"{'Rank':<5} {'Strategy Index':<15} {'Frequency':<10} {'Percentage':<10}")
print("-" * 60)
for i, (strategy_idx, frequency) in enumerate(top10_strategies, 1):
    percentage = (frequency / total_count) * 100
    print(f"{i:<5} {strategy_idx:<15} {frequency:<10} {percentage:.2f}%")
print("-" * 60)

# Print the actual strategies
print("\n\nTop 10 Most Frequent Strategies:")
print("=" * 80)

# Prepare data for JSON
top_strategies_json = []

for i, (strategy_idx, frequency) in enumerate(top10_strategies, 1):
    # Convert strategy_idx to integer
    idx = int(strategy_idx)
    # Check if index is within bounds
    if 0 <= idx < len(strategies):
        strategy = strategies[idx]
        # Get first few lines of the strategy
        strategy_lines = strategy.split('\n')
        concise_strategy = '\n'.join(strategy_lines[:5])  # Show first 5 lines
        if len(strategy_lines) > 5:
            concise_strategy += '\n... (truncated)'
        print(f"\nRank {i} (Index: {idx}, Frequency: {frequency}):")
        print("-" * 80)
        print(concise_strategy)
        print("-" * 80)
        
        # Add to JSON data
        top_strategies_json.append({
            "rank": i,
            "strategy_index": idx,
            "frequency": frequency,
            "percentage": round((frequency / total_count) * 100, 2),
            "full_strategy": strategy,
            "concise_strategy": concise_strategy
        })
    else:
        print(f"\nRank {i} (Index: {idx}, Frequency: {frequency}):")
        print("-" * 80)
        print("Strategy not found (index out of bounds)")
        print("-" * 80)
        
        # Add to JSON data
        top_strategies_json.append({
            "rank": i,
            "strategy_index": idx,
            "frequency": frequency,
            "percentage": round((frequency / total_count) * 100, 2),
            "full_strategy": "Strategy not found (index out of bounds)",
            "concise_strategy": "Strategy not found (index out of bounds)"
        })

# Save to JSON file
output_json_path = "top10_strategies.json"
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(top_strategies_json, f, ensure_ascii=False, indent=2)

print(f"\n\nResults saved to {output_json_path}")
