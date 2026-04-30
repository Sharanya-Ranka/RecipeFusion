import json
import os
import networkx as nx
import re
import logging

logging.basicConfig(
    filename="response_parsing_log.log",
    level=logging.INFO,
    # format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecipeOutputFormatValidator:
    """
    Eval Component x: Format Validation.
    Checks if the output is valid output.
    """

    """
    The model is expected to produce output in the following format

    Original Recipes : <RecipeA>(<CuisineA>) + <RecipeB>(<CuisineB>)

    RecipeA:
    <RecipeA>
    <RecipeJSONA>

    RecipeB:
    <RecipeB>
    <RecipeJSONB>
    
    Fusion Explanation:
    <Fusion Explanation>

    RecipeFusion:
    <RecipeFusion>
    <RecipeJSONFusion>
    """

    def __init__(self, llama_8b_fixes=False, qwen_4b_fixes=False):
        self.llama_8b_fixes = llama_8b_fixes
        self.qwen_4b_fixes = qwen_4b_fixes
        self.expected_keys = {
            "OrigRecipeA",
            "CuisineA",
            "OrigRecipeB",
            "CuisineB",
            "RecipeA_Title",
            "RecipeA_JSON",
            "RecipeA_JSON_parsed",
            "RecipeB_Title",
            "RecipeB_JSON",
            "RecipeB_JSON_parsed",
            "Fusion_Explanation",
            "RecipeFusion_Title",
            "RecipeFusion_JSON",
            "RecipeFusion_JSON_parsed",
        }

    def extract_values(self, output_string: str) -> dict:
        extracted_data = {}

        # 1. Extract the "Original Recipes" line
        # Targeted regex just for this specific single line
        orig_pattern = r"Original Recipes\s*:\s*(?P<OrigRecipeA>[^(]+)\((?P<CuisineA>[^)]+)\)\s*\+\s*(?P<OrigRecipeB>[^(]+)\((?P<CuisineB>[^)]+)\)"
        orig_match = re.search(orig_pattern, output_string, re.IGNORECASE)
        if orig_match:
            for key, value in orig_match.groupdict().items():
                extracted_data[key] = value.strip()

        # Helper function: safely extract content between headers
        def get_section(start_header: str, end_headers: list) -> str:
            ends = "|".join([f"^{h}" for h in end_headers])
            # Look for the start header, capture everything lazily until an end header or the end of the string
            pattern = rf"^{start_header}\s*(.*?)(?=(?:{ends})|\Z)"
            match = re.search(pattern, output_string, re.DOTALL | re.MULTILINE)
            return match.group(1).strip() if match else ""

        # 2. Extract the raw text blocks for each section
        # We pass a list of potential "next headers" so the regex knows when to stop capturing
        recipe_a_block = get_section(
            r"RecipeA:",
            [
                r"RecipeB:",
                r"Fusion Explanation:",
                r"Fusion Strategy:",
                r"RecipeFusion:",
            ],
        )
        recipe_b_block = get_section(
            r"RecipeB:", [r"Fusion Explanation:", r"Fusion Strategy:", r"RecipeFusion:"]
        )
        fusion_exp = get_section(
            r"Fusion Explanation:", [r"RecipeFusion:", r"RecipeA:", r"RecipeB:"]
        )
        recipe_fusion_block = get_section(
            r"RecipeFusion:", [r"RecipeA:", r"RecipeB:", r"Fusion Explanation:"]
        )

        if fusion_exp:
            extracted_data["Fusion_Explanation"] = fusion_exp

        # Helper function: split a recipe block into its Title and JSON components
        def parse_recipe_block(block: str, prefix: str):
            if not block:
                return
            # Safest bet: The JSON payload starts at the first '{' or '['
            json_match = re.search(r"[\{\[]", block)
            if json_match:
                split_idx = json_match.start()
                extracted_data[f"{prefix}_Title"] = (
                    block[:split_idx].strip().split("\n")[0]
                )
                extracted_data[f"{prefix}_JSON"] = block[split_idx:].strip()
            else:
                # Fallback: Just split by the first newline if no brackets are found
                parts = block.split("\n", 1)
                extracted_data[f"{prefix}_Title"] = (
                    parts[0].strip() if len(parts) > 0 else ""
                )
                extracted_data[f"{prefix}_JSON"] = (
                    parts[1].strip() if len(parts) > 1 else ""
                )

        # 3. Parse out the titles and JSONs from the captured blocks
        parse_recipe_block(recipe_a_block, "RecipeA")
        parse_recipe_block(recipe_b_block, "RecipeB")
        parse_recipe_block(recipe_fusion_block, "RecipeFusion")

        return extracted_data

    def apply_llama8b_fixes(self, output_str):
        eval_str = re.sub(r"\*\*", "", output_str)
        eval_str = re.sub(r"```(json)?", "", eval_str)
        # breakpoint()

        return eval_str

    def apply_qwen4b_fixes(self, output_str):
        eval_str = re.sub(r"---", "", output_str)
        eval_str = re.sub(r"```(json)?", "", eval_str)
        # breakpoint()

        return eval_str

    def apply_common_fixes(self, output_str):
        # To fix JSON parsin issues for strings like "amount": 1/4,
        recipe_str_fixed = re.sub(
            r'"amount":\s*([^"]+?),',
            r'"amount": "\1",',
            output_str,
        )

        return recipe_str_fixed

    def validate(self, output_string: str):
        expected_keys = self.expected_keys

        # breakpoint()
        eval_string = self.apply_common_fixes(output_str)
        if self.llama_8b_fixes:
            eval_string = self.apply_llama8b_fixes(eval_string)
        elif self.qwen_4b_fixes:
            eval_string = self.apply_qwen4b_fixes(eval_string)
        else:
            eval_string = eval_string
        # Call your new robust extraction method
        extracted_data = self.extract_values(eval_string)
        # breakpoint()
        # If it found at least some keys, proceed with validation
        errors = []
        if extracted_data:
            jsons_parsed_successfully = 0

            for key in ["RecipeA_JSON", "RecipeB_JSON", "RecipeFusion_JSON"]:
                if key in extracted_data and extracted_data[key]:
                    try:
                        recipe_str_fixed = extracted_data[key]
                        # recipe_str_fixed = re.sub(
                        #     r'"amount":\s*(.*?),',
                        #     r'"amount": "\1",',
                        #     extracted_data[key],
                        # )
                        recipe_json = json.loads(recipe_str_fixed)
                        # breakpoint()
                        extracted_data[key + "_parsed"] = recipe_json
                        jsons_parsed_successfully += 1
                    except json.JSONDecodeError as e:
                        breakpoint()
                        error_str = f"JSON Parsing Error for {key}: {str(e)}"
                        print(error_str)
                        errors.append(error_str)

            missing_keys = expected_keys - extracted_data.keys()
            # breakpoint()
            return dict(
                extracted_data=extracted_data,
                missing_keys=list(missing_keys),
                jsons_parsed_successfully=jsons_parsed_successfully,
                errors=errors,
            )
        else:
            # breakpoint()
            return dict(
                extracted_data=None,
                missing_keys=list(expected_keys),
                jsons_parsed_successfully=0,
                errors=["No extracted data"],
            )


class Validator:
    def __init__(self, target_recipe_keys: list = None, **kwargs):
        # Default keys to look for if none are provided
        self.target_recipe_keys = target_recipe_keys or [
            "RecipeA_JSON_parsed",
            "RecipeB_JSON_parsed",
            "RecipeFusion_JSON_parsed",
        ]

        # Initialize sub-validators
        self.format_validator = RecipeOutputFormatValidator(**kwargs)

    def validate(self, output_str: str) -> dict:
        # 1. Run Format Validation / Extraction
        fmt_val_results = self.format_validator.validate(output_str)

        return {
            "format_validation": fmt_val_results,
        }


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "llama_8b_finetuned.json"
    OUTPUT_FILENAME = "llama_8b_finetuned_parsed.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    with open(os.path.join(FOLDER_PATH, INPUT_FILENAME), "r", encoding="utf-8") as f:
        data = json.load(f)

    validator = Validator(llama_8b_fixes=False, qwen_4b_fixes=False)
    results_list = []
    erroneous_count = 0
    # erroneous_list = [3, 13, 14, 18, 23, 31, 33, 36, 37, 38, 47, 50, 57, 58]
    erroneous_list = []
    for i, entry in enumerate(data):
        # if i not in erroneous_list:
        #     continue
        output_str = entry.get(
            "fixed_model_generated_response", entry["model_generated_response"]
        )
        # breakpoint()
        results = validator.validate(output_str)
        # print(json.dumps(results["recipe_validation"], indent=2))
        results_list.append({"request_data": entry, **results})
        if results["format_validation"]["jsons_parsed_successfully"] < 3:
            erroneous_list.append(i)
            logger.info(
                f"{i}\n Errors: {results["format_validation"]['errors']}\nJSONs parsed={results["format_validation"]['jsons_parsed_successfully']}"
            )
            logger.info(f"Output_str=\n{output_str}")
        # logger.info(f"{i}", end=",")
        # logger.info(results["format_validation"][

        # print(json.dumps(results["recipe_validation"], indent=2))
        # print()
        # breakpoint()

    # print(f"Number of erroneous outputs = {erroneous_count} out of {len(data)}")
    logger.info(f"Erroneous inds = {erroneous_list}")

    # Save the results to a new JSON file
    with open(os.path.join(FOLDER_PATH, OUTPUT_FILENAME), "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=4)
