from datasets import load_dataset, concatenate_datasets, Dataset

DATASETS = [
    #{"name": "bookcorpus/bookcorpus", "stream": True},
    {"name": "andersonbcdefg/cc-stories-parquet", "stream": True},
    {"name": "EleutherAI/the_pile_deduplicated", "stream": True},
    {"name": "fddemarco/pushshift-reddit-comments", "stream": True},
    {"name": "vblagoje/cc_news", "stream": True},
]

def print_one_example(dataset_name):
    print(f"\nExample from dataset: {dataset_name}")
    ds = load_dataset(dataset_name, split="train", streaming=True)
    example = next(iter(ds))
    print(example)

def get_streamed_subset(dataset_info, sample_size=10000):
    ds_iter = load_dataset(dataset_info["name"], split="train", streaming=True)
    
    # Take up to sample_size examples efficiently
    sampled = list(ds_iter.take(sample_size))
    
    # If fewer than sample_size, use all (handles short datasets)
    if not sampled:
        return None  # Skip empty datasets
    
    # Shuffle the sampled list for per-dataset randomness
    import random
    random.shuffle(sampled)
    
    # Convert to regular Dataset (not IterableDataset)
    return Dataset.from_list(sampled)

# Display one example line from each dataset
for ds in DATASETS:
    try:
        print_one_example(ds["name"])
    except Exception as e:
        print(f"Error loading {ds['name']}: {e}")

# Sampling size
subset_size = 50000

# Load, sample, and store datasets
subsets = []
for ds in DATASETS:
    try:
        print(f"Loading and sampling from {ds['name']}...")
        subset = get_streamed_subset(ds, subset_size)
        if subset is not None:
            subsets.append(subset)
            print(f"Successfully sampled {len(subset)} examples from {ds['name']}")
    except Exception as e:
        print(f"Error with {ds['name']}: {e}")

# Concatenate all subsets into one dataset
if subsets:
    merged_dataset = concatenate_datasets(subsets)
    # Shuffle the merged dataset
    shuffled_dataset = merged_dataset.shuffle(seed=42)
    
    # Save the resulting dataset locally
    shuffled_dataset.to_parquet("merged_shuffled_subset.parquet")
    print(f"Saved a merged, shuffled subset with {len(shuffled_dataset)} samples.")
else:
    print("No valid subsets to merge. Check dataset availability or reduce subset_size.")

