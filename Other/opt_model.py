"""
Downloading the model 
"""
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import hf_hub_download, HfApi
import os
import torch

model_repo = "facebook/opt-125m"
total_size = 0
pytorch_model_bin_size = 0
required_files = [
    "config.json",
    "generation_config.json",
    "pytorch_model.bin",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json"
]

print("Downloading files...")
for filename in required_files:
    file_path = hf_hub_download(
        repo_id=model_repo, 
        filename=filename, 
        token=''#give your token
    )
    file_size = os.path.getsize(file_path)
    print(f"Downloaded {filename} to {file_path} ({file_size / (1024 ** 2):.2f} MB)")
    total_size += file_size
    if filename == "pytorch_model.bin":
        pytorch_model_bin_size = file_size
print(f"All files downloaded to {file_path}")
print(f"Total model files size: {total_size / (1024 ** 2):.2f} MB ({total_size / (1024 ** 3):.2f} GB)")
