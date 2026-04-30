import os
import json
from vllm import LLM, SamplingParams

# 1. Path setup
folder_path = "your/path/here"
input_filename = "requests.json"
output_filename = "fusion_results.json"

HF_HUB_TOKEN = "HUB TOKEN HERE"
# HF_MODEL_ID = "HuggingfaceSharanya/qwen-recipe-mergedv8"
HF_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

input_path = os.path.join(folder_path, input_filename)
output_path = os.path.join(folder_path, output_filename)

# 2. Load requests from JSON
with open(input_path, "r") as f:
    requests_data = json.load(f)

# 3. Configure vLLM Engine & Sampling
# Note: Zephyr-7b-beta uses a specific chat template
llm = LLM(
    model=HF_MODEL_ID, hf_token=HF_HUB_TOKEN  # Or use True to use logged-in credentials
)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=10000,  # Adjusted from 10k as 7b models usually have 4k-8k limits
)

# 4. Prepare all prompts (The Batching Phase)
system_message = "You are a Fusion Chef. You follow a 4-step process: 1. Generate a classic recipe for Cuisine A. 2. Generate a classic recipe for Cuisine B. 3. Identify a Fusion Strategy and Explanation. 4. Create the final Fusion Recipe."

formatted_prompts = []
for item in requests_data:
    cuisine1 = item.get("cuisine1")
    cuisine2 = item.get("cuisine2")

    # We use a chat template format that Zephyr understands
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"Create a fusion of {cuisine1} and {cuisine2}"},
    ]
    formatted_prompts.append(messages)

# 5. Generate outputs in one batch
print(f"Starting batch inference for {len(formatted_prompts)} requests...")
# vLLM handles the chat template conversion automatically if you pass 'messages'
outputs = llm.chat(messages=formatted_prompts, sampling_params=sampling_params)

# 6. Process and save results
results_log = []
for i, output in enumerate(outputs):
    generated_text = output.outputs[0].text
    results_log.append({"input": requests_data[i], "fusion_recipe": generated_text})

with open(output_path, "w") as f:
    json.dump(results_log, f, indent=4)

print(f"Done! Results saved to {output_filename}")
