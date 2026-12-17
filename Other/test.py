from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import sys
# Load fine-tuned model and tokenizer from local directory
model_path = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(model_path)
model_topk = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto"  # Auto-distribute across available GPUs
)
# Create a text generation pipeline
text_gen = pipeline("text-generation", model=model_topk, tokenizer=tokenizer)

# Test the model with a prompt
prompt = "Explain about text generation?"
inputs = tokenizer(prompt, return_tensors="pt")
result = text_gen(prompt,do_sample=True)
print("Model output:")
print(result[0]['generated_text'])
