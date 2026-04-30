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

output_path = os.path.join(folder_path, output_filename)

llm = LLM(
    model=HF_MODEL_ID,
    max_model_len=20000,
    max_num_seqs=1,  # , hf_token=HF_HUB_TOKEN  # Or use True to use logged-in credentials
)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=10000,  # Adjusted from 10k as 7b models usually have 4k-8k limits
)

# 4. Prepare all prompts (The Batching Phase)
system_message = """
**Role:** You are an elite AI Fusion Chef and Culinary Architect. Your expertise lies in the molecular and cultural synthesis of disparate cuisines to create innovative, viable, and delicious dishes.

**Task:** I will provide you with two cuisines. You must:
1.  Identify one iconic dish from **Cuisine A** and one from **Cuisine B**.
2.  Provide a detailed description and a technical JSON recipe for both.
3.  Develop a **Fusion Strategy** (formatted as `COMPONENT_A + COMPONENT_B`) and a professional explanation.
4.  Synthesize a final **Fusion Recipe** that merges the two, outputting a unique name and a full technical JSON recipe.

**JSON Schema Requirements:**
Every recipe must follow this exact JSON structure:
* `description`: A rich, 3-4 sentence culinary summary.
* `ingredients`: List of objects with `id`, `name`, `amount` (number/string), and `unit`.
* `containers`: List of objects with `id` and `name`.
* `steps`: List of objects. Each step MUST contain:
    * `comment`: A header or sub-step label.
    * `action`: A high-level verb (e.g., "SOAK", "SAUTE", "MIX").
    * `inputs`: List of ingredient or container IDs used.
    * `result_name`: The name of the resulting component.
    * `instruction`: A natural language sentence describing the action.
    * `kw_inputs`: A list of lists for metadata (e.g., `[["container", "skillet"], ["time", "5 min"]]`).

**Output Format:**
Follow this exact layout:

Original Recipes: [Dish A] ([Cuisine A]) + [Dish B] ([Cuisine B])

RecipeA:
[Dish Name]
[JSON Data]

RecipeB:
[Dish Name]
[JSON Data]

Fusion Strategy:
[KEYWORD_A + KEYWORD_B]

Fusion Explanation:
[Detailed paragraph explaining the culinary logic, flavor profile, and why these elements were chosen to merge.]

RecipeFusion:
[New Fusion Dish Name]
[JSON Data]
"""

user_message = """
**Input Cuisines:**
Cuisine A: Indian
Cuisine B: Italian
"""

formatted_prompts = []
# We use a chat template format that Zephyr understands
messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": user_message},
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
    results_log.append({"input": user_message, "fusion_recipe": generated_text})

with open(output_path, "w") as f:
    json.dump(results_log, f, indent=4)

print(f"Done! Results saved to {output_filename}")
