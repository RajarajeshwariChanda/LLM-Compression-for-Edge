import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import sys
# Load fine-tuned model and tokenizer from local directory
model_path = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(model_path)
model= AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto"  # Auto-distribute across available GPUs
)
def replace_activations(module):
    # Replace if the module itself matches
    if module.__class__.__name__ in ["SwiGLU", "SiLUActivation"]:
        return nn.ReLU()
    
    # Recursively check children modules
    for name, child in module.named_children():
        replaced = replace_activations(child)
        if replaced is not None:
            setattr(module, name, replaced)
    
    # Check additional attributes in the module which may store activations
    # For example model.layers.0.mlp.act_fn is possibly an attribute, not child module
    for attr_name in dir(module):
        try:
            attr_value = getattr(module, attr_name)
            if attr_value is not None and attr_value.__class__.__name__ in ["SwiGLU", "SiLUActivation"]:
                setattr(module, attr_name, nn.ReLU())
        except AttributeError:
            continue

    return None

# Apply replacement to the whole model
replace_activations(model)
print("Replacement with ReLU done.")
torch.save(model.state_dict(), "replaced_model.pth")
print(f"Replaced model saved to {save_path}")
