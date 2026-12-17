from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch,sys
# Load fine-tuned model and tokenizer from local directory
model_path = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto"  # Auto-distribute across available GPUs
)
# List to collect sparsity per layer
activations_sparsity = []
hook_handles = []

def hook_fn(module, input, output):
    # Calculate fraction of zeros in activations (ReLU output sparsity)
    sparsity = (output == 0).float().mean().item()
    activations_sparsity.append(sparsity)

# Register hooks only once
for name, module in model.named_modules():
    if isinstance(module, torch.nn.ReLU):
        handle = module.register_forward_hook(hook_fn)
        hook_handles.append(handle)

# Prepare input text and tokenize
text = "What are we having for dinner"
inputs = tokenizer(text, return_tensors="pt").input_ids

# Forward pass to trigger hooks
activations_sparsity.clear()
with torch.no_grad():
    _ = model(inputs)

# Print activation sparsity of each ReLU layer
for i, sparsity in enumerate(activations_sparsity):
    print(f"ReLU Layer {i+1} sparsity: {sparsity*100:.2f}%")

# Remove hooks (important!)
for h in hook_handles:
    h.remove()

