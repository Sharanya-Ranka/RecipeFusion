import random
import os
import json
from typing import List, Dict, Any
import dotenv
from openai import OpenAI
import itertools
from langchain_core.messages import SystemMessage, HumanMessage
import re
import logging

logging.basicConfig(
    level=logging.DEBUG,
    filename="data_creation.log",
    encoding="utf-8",
)

logger = logging.getLogger(__name__)

# Setup the error logger
error_logger = logging.getLogger("recipe_error_logger")
error_logger.setLevel(logging.ERROR)

# Create a file handler that logs to 'parsing_errors.log'
file_handler = logging.FileHandler("parsing_errors.log")
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)
error_logger.addHandler(file_handler)


SYSTEM_PROMPT = """
**Role:** You are an elite AI Fusion Chef and Culinary Architect. Your expertise lies in the molecular and cultural synthesis of disparate cuisines to create innovative, viable, and delicious dishes.

**Task:** I will provide you with two cuisines. You must:
1.  Identify one iconic dish from **Cuisine A** and one from **Cuisine B**.
2.  Provide a detailed description and a technical JSON recipe for both.
3.  Develop and explain the Fusion Strategy.
4.  Synthesize a final **Fusion Recipe** that merges the two, outputting a unique name and a full technical JSON recipe.
5.  The steps in all technical JSON recipes should conform to a Directed Acyclic Graph (DAG) structure. 

**JSON Schema Requirements:**
Every recipe must follow this exact JSON structure:
* `description`: A rich, 3-4 sentence culinary summary.
* `ingredients`: List of objects with `name`, `amount` (number/string), and `unit`.
* `steps`: List of objects. Each step MUST contain:
	* `instruction`: A natural language sentence describing the action to perform in this step. May include ingredients, containers and other descriptive language.
    * `action`: A high-level verb (e.g., "SOAK", "SAUTE", "MIX").
    * `inputs`: List of ingredient or previous result names used. Names should be exact matches with ingredient names or previous result_name.
    * `result_name`: The name of the resulting component.
    * `metadata`: A list of lists for structured metadata. Use this to highlight containers, cook times, visual cue, size of cut etc.  (e.g., `[["container", "skillet"], ["time", "5 min"]]`).

**Output Format:**
Follow this exact layout:

Original Recipes: [Dish A] ([Cuisine A]) + [Dish B] ([Cuisine B])

RecipeA:
[Dish Name]
[JSON Data]

RecipeB:
[Dish Name]
[JSON Data]

Fusion Explanation:
[Detailed paragraph explaining the culinary logic, flavor profile, and why these elements were chosen to merge.]

RecipeFusion:
[New Fusion Dish Name]
[JSON Data]
"""
USER_MESSAGE_TEMPLATE = """
**Input Cuisines:**
Cuisine A: {CUISINE_A}
Cuisine B: {CUISINE_B}
"""

MODEL_NAME = "gpt-5-mini"  # Placeholder for the actual model you want to use


def getLLMModel(model_name: str, **kwargs):
    return ChatOpenAI(model=model_name, **kwargs)


def generate_pairs(recipes):
    pairs = sorted(itertools.combinations(recipes, 2))

    return pairs


def parse_fusion_recipes(llm_output: str) -> dict:
    """
    Extracts dish names, JSON recipes, and explanations from an LLM output string.
    """
    result = {
        "dish_a": None,
        "recipe_a_json": None,
        "dish_b": None,
        "recipe_b_json": None,
        "fusion_explanation": None,
        "dish_fusion": None,
        "recipe_fusion_json": None,
    }

    # Helper to extract the JSON object, ignoring markdown like ```json ... ```
    def extract_json(text_block: str):
        start = text_block.find("{")
        end = text_block.rfind("}")
        if start != -1 and end != -1:
            json_str = text_block[start : end + 1]
            try:
                amount_normalized = re.sub(
                    r'"amount":\s*([^"]+?),', r'"amount": "\1",', json_str
                )

                # breakpoint()
                return json.loads(amount_normalized)  # Returns a parsed dict
            except json.JSONDecodeError as err:
                # breakpoint()
                print(f"Failed to parse JSON recipe")
                error_logger.error(
                    f"ERROR\n{err}\nRAW CONTENT:\n{text_block}\n{'-'*50}"
                )
                return {}  # Fallback to string if the LLM output invalid JSON
        return None

    def normalize_amounts(json_recipe):
        # new_ingredients = []
        # for ing in json_recipe.get("ingredients", []):
        #     amount = ing["amount"]
        #     if not isinstance(amount, str):
        #         # Try to convert to string for uniformity
        #         ing["amount"] = str(amount)
        #     new_ingredients.append(ing)

        # json_recipe["ingredients"] = new_ingredients
        return json_recipe

    # 1. Extract Recipe A
    # Match "RecipeA:", capture the first line as the dish name, and the rest until "RecipeB:"
    match_a = re.search(
        r"RecipeA:\s*\n([^\n]+)\n(.*?)(?=\n*RecipeB:)", llm_output, re.DOTALL
    )
    if match_a:
        result["dish_a"] = match_a.group(1).strip()
        result["recipe_a_json"] = normalize_amounts(extract_json(match_a.group(2)))

    # 2. Extract Recipe B
    # Capture dish name and JSON until "Fusion Explanation:"
    match_b = re.search(
        r"RecipeB:\s*\n([^\n]+)\n(.*?)(?=\n*Fusion Explanation:)", llm_output, re.DOTALL
    )
    if match_b:
        result["dish_b"] = match_b.group(1).strip()
        result["recipe_b_json"] = normalize_amounts(extract_json(match_b.group(2)))

    # 3. Extract Fusion Explanation
    # Capture everything until "RecipeFusion:"
    match_exp = re.search(
        r"Fusion Explanation:\s*\n(.*?)(?=\n*RecipeFusion:)", llm_output, re.DOTALL
    )
    if match_exp:
        result["fusion_explanation"] = match_exp.group(1).strip()

    # 4. Extract Recipe Fusion
    # Capture dish name and the remaining text as JSON
    match_fusion = re.search(r"RecipeFusion:\s*\n([^\n]+)\n(.*)", llm_output, re.DOTALL)
    if match_fusion:
        result["dish_fusion"] = match_fusion.group(1).strip()
        result["recipe_fusion_json"] = normalize_amounts(
            extract_json(match_fusion.group(2))
        )

    return result


def generate_single_fusion_recipe(model, cuisine_pair):
    cuisine_a, cuisine_b = cuisine_pair

    user_prompt = USER_MESSAGE_TEMPLATE.format(CUISINE_A=cuisine_a, CUISINE_B=cuisine_b)

    try:
        # breakpoint()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = None
        breakpoint()
        response = model.invoke(messages)

        logger.info(
            f"LLM response received.\n{cuisine_pair}\n{response.content}\n{response.usage_metadata}"
        )
        fusion_result = response.content

        fusion_result_json = parse_fusion_recipes(fusion_result)

        # Merge the original recipe data with the new annotations
        return dict(
            cuisine_a=cuisine_a,
            cuisine_b=cuisine_b,
            fusion_result=fusion_result,
            fusion_result_json=fusion_result_json,
        )

    except Exception as e:
        raise


def generate_single_request(cuisine_pair):
    if random.random() < 0.5:
        cuisine_pair = (cuisine_pair[1], cuisine_pair[0])

    cuisine_a, cuisine_b = cuisine_pair
    user_prompt = USER_MESSAGE_TEMPLATE.format(CUISINE_A=cuisine_a, CUISINE_B=cuisine_b)

    request = {
        "custom_id": "fusion_recipes_{}_{}.json".format(
            cuisine_pair[0], cuisine_pair[1]
        ),
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": MODEL_NAME,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 20000,
            "input": [
                {
                    "role": "developer",
                    "content": SYSTEM_PROMPT,
                },
                {"role": "user", "content": user_prompt},
            ],
        },
    }

    return request


def generate_requests_file(cuisine_pairs, output_path="fusion_requests.jsonl"):
    """JSONL file with one request per line, to be used for batch inference"""
    requests = [generate_single_request(pair) for pair in cuisine_pairs]

    with open(output_path, "w") as f:
        for entry in requests:
            f.write(json.dumps(entry) + "\n")


def process_recipes(
    input_path: str, output_path: str, n=5, start_index=0, save_interval=5
):
    """Loads, processes, and saves the annotated recipe pairs."""

    # Load input data
    with open(input_path, "r") as f:
        cuisines = sorted(json.load(f))

    cuisine_pairs = generate_pairs(cuisines)

    # breakpoint()

    cuisine_pairs_to_process = cuisine_pairs[start_index:n]

    generate_requests_file(cuisine_pairs_to_process, output_path=output_path)

    # if not os.getenv("OPENAI_API_KEY"):
    #     raise ValueError("OPENAI_API_KEY environment variable not set.")

    # model = getLLMModel("gpt-5-mini", temperature=0.7, reasoning_effort="low")

    # annotated_recipes = []

    # for i, pair in enumerate(cuisine_pairs):
    #     if i < start_index:
    #         continue
    #     if i >= n:
    #         break

    #     print(f"-> Processing Cuisine Pair {i+1}/{len(cuisine_pairs)}...")

    #     annotated = generate_single_fusion_recipe(model, pair)
    #     annotated_recipes.append(annotated)

    #     saved = try_saving(
    #         i, save_interval, output_path, annotated_recipes, force=False
    #     )

    #     if saved:
    #         annotated_recipes = []

    # try_saving(i, save_interval, output_path, annotated_recipes, force=True)


# def try_saving(
#     i: int,
#     save_interval: int,
#     output_path: str,
#     annotated_recipes: List[Dict[str, Any]],
#     force=False,
# ):
#     if (i % save_interval == 0 and i > 0) or force:
#         print(f"Saving progress after {i} recipes...")
#         if os.path.isfile(output_path):
#             with open(output_path, "r") as f:
#                 prev_annotations = json.load(f)
#             annotated_recipes = prev_annotations + annotated_recipes
#         with open(output_path, "w") as f:
#             json.dump(annotated_recipes, f, indent=2)

#         return True
#     else:
#         return False

#     # breakpoint()


def create_requests():
    # Define file paths
    DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Datav3"
    INPUT_FILE = os.path.join(DATA_FOLDER, "cuisines.json")
    REQUESTS_FILE = os.path.join(DATA_FOLDER, "fusion_requests.jsonl")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes.json")
    random.seed(42)

    # breakpoint()

    process_recipes(INPUT_FILE, REQUESTS_FILE, n=100000, start_index=0, save_interval=1)


def send_requests():
    DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Datav3"
    REQUESTS_FILE = os.path.join(DATA_FOLDER, "fusion_requests.jsonl")

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    batch_input_file = client.files.create(
        file=open(REQUESTS_FILE, "rb"), purpose="batch"
    )

    print(f"batch input file: {batch_input_file}")

    batch_input_file_id = batch_input_file.id
    response = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={"description": "recipe fusion batch job"},
    )
    print(f"batch creation response: {response}")

    return response


def list_batches():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    batches = client.batches.list()
    print(batches)


def check_batch_status(batch_id):
    client = OpenAI()
    batch_status = client.batches.retrieve(batch_id)
    print(batch_status)


def print_batch_results(file_id):
    client = OpenAI()
    file_response = client.files.content(file_id)
    # breakpoint()
    print(file_response.text)


def save_results_to_file(file_id, output_path):
    client = OpenAI()
    file_response = client.files.content(file_id)

    with open(output_path, "w") as f:
        f.write(file_response.text)


def process_and_save_results(file_path, output_path="fusion_results.jsonl"):
    with open(file_path, "r") as f:
        text_block = f.read()

    # 3. Parse JSONL content into a list of dictionaries
    results = []
    # file_response.text contains the raw JSONL string
    for line in text_block.strip().split("\n"):
        if not line:
            continue

        data = json.loads(line)

        # Extract the specific model response for convenience
        # This assumes a standard Chat Completion structure
        custom_id = data.get("custom_id")
        mo = re.match(r"fusion_recipes_(.+)_(.+)\.json", custom_id)
        cuisine_a = mo.group(1) if mo else None
        cuisine_b = mo.group(2) if mo else None
        response_body = data.get("response", {}).get("body", {})

        # Pulling the content of the message
        message_content = next(
            (
                op
                for op in response_body.get("output", {"type": None})
                if op.get("type") == "message"
            )
        )["content"][0]["text"]

        parsed_message_content = parse_fusion_recipes(message_content)

        results.append(
            {
                "cuisine_a": cuisine_a,
                "cuisine_b": cuisine_b,
                "raw_response": message_content,
                "fusion_result_json": parsed_message_content,
            }
        )

        # breakpoint()

    # 4. Save the structured results to a JSONL file
    with open(output_path, "w") as f:
        for entry in results:
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    # create_requests()
    # batch_info = send_requests()
    # check_batch_status("batch_69e1e46b3478819099eb09c06998c0d8")
    # print_batch_results("file-4mp4hePqyqWkkGdvReHCm2")
    # save_results_to_file("file-KDrt1xtHVk6XmpQeMQLe7a", "raw_fusion_results.txt")
    process_and_save_results("raw_fusion_results.txt", "fusion_results_temp.jsonl")
    # list_batches()
