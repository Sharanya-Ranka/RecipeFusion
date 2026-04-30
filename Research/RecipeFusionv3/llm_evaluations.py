import json
import os
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import re

from llm_evaluations_prompts import (
    CULINARY_CREATIVITY_PROMPT,
    CAUSAL_REALISM_PROMPT,
    CULINARY_VIABILITY_PROMPT,
)
from langchain_core.messages import SystemMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from utils import extract_json, fill_prompt_template
import logging

logger = logging.getLogger(__name__)


# def low_reasoning_gpt5mini(context):
#     logger.info("Invoking LLM (gpt-5-mini)...")
#     try:
#         llm = ChatOpenAI(
#             model="gpt-5-mini", temperature=0.3, reasoning_effort="minimal"
#         )
#         response = llm.invoke(context)
#         logger.info(
#             f"LLM response received successfully.\n{response.content}\n{response.usage_metadata}"
#         )
#         return response
#     except Exception as e:
#         logger.error(f"LLM invocation failed: {str(e)}")
#         return None


def getLLM(model_name="gpt-5-mini", **kwargs):
    if model_name == "gpt-5-mini":
        return ChatOpenAI(model=model_name, **kwargs)
    elif model_name.startswith("gemini"):
        if "temperature" not in kwargs:
            kwargs["temperature"] = 0.3
        return ChatGoogleGenerativeAI(model=model_name, **kwargs)
    else:
        raise ValueError(f"Model {model_name} not supported.")


class CreativityEvaluator:
    def __init__(self, model):
        self.model = model
        self.prompt_template = CULINARY_CREATIVITY_PROMPT

    def evaluate(self, json_data: dict):
        result = self.getModelEvaluation(json_data)

        return result

    def getModelEvaluation(self, example):
        filled_prompt = SystemMessage(
            content=fill_prompt_template(
                self.prompt_template,
                dict(TARGET_OUTPUT=example.get("llm_output", "")),
            )
        )

        human_msg = HumanMessage(content="Perform the evaluation as instructed above.")

        response = self.model.invoke([filled_prompt, human_msg])
        # breakpoint()

        response_json = extract_json(response.content)
        if response_json:
            return response_json

        return None


class CausalRealismEvaluator:
    def __init__(self, model):
        self.model = model
        self.prompt_template = CAUSAL_REALISM_PROMPT

    def evaluate(self, json_data: dict):
        result = self.getModelEvaluation(json_data)

        return result

    def getModelEvaluation(self, example):
        filled_prompt = SystemMessage(
            content=fill_prompt_template(
                self.prompt_template,
                dict(TARGET_OUTPUT=example.get("llm_output", "")),
            )
        )
        human_msg = HumanMessage(content="Perform the evaluation as instructed above.")

        response = self.model.invoke([filled_prompt, human_msg])
        # breakpoint()

        response_json = extract_json(response.content)
        if response_json:
            return response_json

        return None


class CulinaryViabilityEvaluator:
    def __init__(self, model):
        self.model = model
        self.prompt_template = CULINARY_VIABILITY_PROMPT

    def evaluate(self, json_data: dict):
        result = self.getModelEvaluation(json_data)

        return result

    def getModelEvaluation(self, example):
        filled_prompt = SystemMessage(
            content=fill_prompt_template(
                self.prompt_template,
                dict(TARGET_OUTPUT=example.get("llm_output", "")),
            )
        )
        human_msg = HumanMessage(content="Perform the evaluation as instructed above.")

        response = self.model.invoke([filled_prompt, human_msg])
        # breakpoint()

        response_json = extract_json(response.content)
        if response_json:
            return response_json

        return None


class Evaluator:
    def __init__(self, model):
        self.model = model
        self.creativity_evaluator = CreativityEvaluator(model)
        self.causal_realism_evaluator = CausalRealismEvaluator(model)
        self.culinary_viability_evaluator = CulinaryViabilityEvaluator(model)

    def evaluate(self, llm_output: str):
        creativity_result = self.creativity_evaluator.evaluate(
            {"llm_output": llm_output}
        )
        causal_realism_result = self.causal_realism_evaluator.evaluate(
            {"llm_output": llm_output}
        )
        culinary_viability_result = self.culinary_viability_evaluator.evaluate(
            {"llm_output": llm_output}
        )
        return {
            "creativity_evaluation": creativity_result,
            "causal_realism_evaluation": causal_realism_result,
            "culinary_viability_evaluation": culinary_viability_result,
        }


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = (
        "llama_8b_base.json"  # "qwen_4b_finetuned_evals_deterministic.json"
    )
    MODEL_NAME = "gemini-2.5-flash"  # "gpt-5-mini" "gemini-2.5-flash"
    OUTPUT_FILENAME = f"llama_8b_json_evals_heuristic_{MODEL_NAME}.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    with open(os.path.join(FOLDER_PATH, INPUT_FILENAME), "r", encoding="utf-8") as f:
        data = json.load(f)

        # breakpoint()

        fusion_recipe_data = []
        for i, entry in enumerate(data[:3]):
            try:
                breakpoint()
                fusion_recipe_data.append(
                    re.search(
                        r"(RecipeFusion.*)",
                        entry["model_generated_response"],
                        re.DOTALL | re.MULTILINE,
                    ).group(1)
                )
                # fusion_recipe_data.append(
                #     entry["validation_results"]["format_validation"]["extracted_data"][
                #         "RecipeFusion_JSON_parsed"
                #     ]
                # )
            except KeyError:
                print(
                    f"KeyError: Missing expected keys in entry {i}. Skipping this entry."
                )
                continue

    breakpoint()

    evaluator = Evaluator(model=getLLM(MODEL_NAME))
    results_list = []
    for entry in fusion_recipe_data:
        output_str = entry
        results = evaluator.evaluate(output_str)
        results_list.append({"request_data": entry, "evaluation_results": results})

    # Save the results to a new JSON file
    with open(os.path.join(FOLDER_PATH, OUTPUT_FILENAME), "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=4)

    print(json.dumps(results, indent=4))
