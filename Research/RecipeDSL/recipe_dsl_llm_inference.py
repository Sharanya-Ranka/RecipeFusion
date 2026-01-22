from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM
import torch

# Path to your saved model directory (where adapter_model.bin or safetensors resides)
local_model_path = "./cpu_test/checkpoint-100"  # OR specific checkpoint like "./cpu_test/checkpoint-500"

# 1. Load the Tokenizer (usually saved with the model, or load from base)
tokenizer = AutoTokenizer.from_pretrained(local_model_path)

# 2. Load the Model (Base + Adapter) automatically
model = AutoPeftModelForCausalLM.from_pretrained(
    local_model_path,
    device_map="auto",  # Use "cpu" if on CPU-only machine
    torch_dtype=torch.float32,  # Use float16 if on GPU
)

# 3. Switch to Eval Mode
model.eval()

# 2. Define the Test Prompt (System + User)
messages = [
    {
        "role": "system",
        "content": "You are an expert Chef/Coder. Convert the user's request into a functional Cooking Graph using the ChefCode DSL.",
    },
    {
        "role": "user",
        "content": "Generate a unique recipe with these qualities:\n- Cuisine: Filipino\n- Flavor: sweet, savory, umami\n- Texture: tender, juicy",
    },
]

# 3. Apply Chat Template
# 'add_generation_prompt=True' is CRITICAL. It appends the "<|im_start|>assistant" token
# to the end, signaling the model to start generating the response.
input_text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

# 4. Tokenize inputs (Ensure they are on CPU)
inputs = tokenizer(input_text, return_tensors="pt").to("cpu")

# 5. Generate
# We use torch.no_grad() to save memory since we aren't training anymore
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,  # Adjust based on how long you expect the recipe to be
        do_sample=True,  # Add variety (False = deterministic greedy decoding)
        temperature=0.1,
        top_p=0.9
    )

# 6. Decode the Output
# The 'outputs' tensor contains [Input Tokens + New Tokens].
# We slice it to print ONLY the new generated tokens.
input_length = inputs["input_ids"].shape[1]
generated_tokens = outputs[0][input_length:]

final_output = tokenizer.decode(generated_tokens, skip_special_tokens=True)

print("\n--- GENERATED RECIPE DSL ---")
print(final_output)
