from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch,sys
from torch.utils.flop_counter import FlopCounterMode
def get_flops(model, input_tensor):
    model.eval()
    with FlopCounterMode(model) as flop_counter:
        model(input_tensor)
    total_flops = flop_counter.get_total_flops()
    return total_flops

model_path=sys.argv[1]
model = AutoModelForCausalLM.from_pretrained(model_path)
input_tensor = torch.randint(0, 1000, (1, 128))  # batch_size=1, seq_len=128
flops = get_flops(model, input_tensor)
print(f"FLOPs of the given model is: {flops}")

