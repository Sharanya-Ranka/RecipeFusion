import json
import os
import re
from openai import OpenAI

from google import genai
from google.genai import types

from llm_evaluations_prompts import (
    CULINARY_CREATIVITY_PROMPT,
    CAUSAL_REALISM_PROMPT,
    CULINARY_VIABILITY_PROMPT,
)
import logging

logger = logging.getLogger(__name__)


def createOpenAIBatchRequest(custom_id, model_name, developer_prompt, user_prompt):
    request = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model_name,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 2000,
            "input": [
                {
                    "role": "developer",
                    "content": developer_prompt,
                },
                {"role": "user", "content": user_prompt},
            ],
        },
    }

    return request


def createGeminiBatchRequest(custom_id, model_name, developer_prompt, user_prompt):
    request = {
        "key": custom_id,
        "request": {
            "system_instruction": {"parts": [{"text": developer_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "thinking_config": {"include_thoughts": False, "thinking_budget": 0}
            },
        },
    }

    return request
    # Similarly for CAUSAL_REALISM_PROMPT, CULINARY_VIABILITY_PROMPT


def createAndSaveBatchRequests(datapoints, model_name, partial_id, output_filepath):
    requests = []

    for dp in datapoints:
        cuisine_a = dp["request_data"]["cuisine_a"]
        cuisine_b = dp["request_data"]["cuisine_b"]

        fusion_explain = dp["format_validation"]["extracted_data"]["Fusion_Explanation"]
        fusion_recipe = json.dumps(
            dp["format_validation"]["extracted_data"]["RecipeFusion_JSON_parsed"]
        )

        output_to_eval = f"# LLM Response to Evaluate\n\nCuisines: {cuisine_a} + {cuisine_b}\n\nFusion Explanation:\n{fusion_explain}\n\nFusion Recipe={fusion_recipe}"
        partial_id2 = f"{partial_id}_{cuisine_a}_{cuisine_b}"

        if model_name == "gpt-5-mini":
            # 1. Culinary Creativity Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_culinary_creativity",
                    model_name,
                    developer_prompt=CULINARY_CREATIVITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 2. Causal Realism Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_causal_realism",
                    model_name,
                    developer_prompt=CAUSAL_REALISM_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 3. Culinary Viability Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_culinary_viability",
                    model_name,
                    developer_prompt=CULINARY_VIABILITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )

        elif model_name == "gemini-2.5-flash":
            # 1. Culinary Creativity Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_culinary_creativity",
                    model_name,
                    developer_prompt=CULINARY_CREATIVITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 2. Causal Realism Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_causal_realism",
                    model_name,
                    developer_prompt=CAUSAL_REALISM_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 3. Culinary Viability Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_culinary_viability",
                    model_name,
                    developer_prompt=CULINARY_VIABILITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )

    # breakpoint()
    # Save requests in a JSONL file (1 line per request) in output_filepath
    with open(output_filepath, "w", encoding="utf-8") as f:
        for request in requests:
            f.write(json.dumps(request) + "\n")

    return output_filepath


def createAndSaveTeacherBatchRequests(
    datapoints, model_name, partial_id, output_filepath
):
    requests = []

    for dp in datapoints:
        cuisine_a = dp["request_data"]["cuisine_a"]
        cuisine_b = dp["request_data"]["cuisine_b"]

        fusion_explain = dp["request_data"]["fusion_result_json"]["fusion_explanation"]
        fusion_recipe = json.dumps(
            dp["request_data"]["fusion_result_json"]["recipe_fusion_json"]
        )

        # breakpoint()

        output_to_eval = f"# LLM Response to Evaluate\n\nCuisines: {cuisine_a} + {cuisine_b}\n\nFusion Explanation:\n{fusion_explain}\n\nFusion Recipe={fusion_recipe}"
        partial_id2 = f"{partial_id}_{cuisine_a}_{cuisine_b}"

        if model_name == "gpt-5-mini":
            # 1. Culinary Creativity Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_culinary_creativity",
                    model_name,
                    developer_prompt=CULINARY_CREATIVITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 2. Causal Realism Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_causal_realism",
                    model_name,
                    developer_prompt=CAUSAL_REALISM_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 3. Culinary Viability Request
            requests.append(
                createOpenAIBatchRequest(
                    f"{partial_id2}_culinary_viability",
                    model_name,
                    developer_prompt=CULINARY_VIABILITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )

        elif model_name == "gemini-2.5-flash":
            # 1. Culinary Creativity Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_culinary_creativity",
                    model_name,
                    developer_prompt=CULINARY_CREATIVITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 2. Causal Realism Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_causal_realism",
                    model_name,
                    developer_prompt=CAUSAL_REALISM_PROMPT,
                    user_prompt=output_to_eval,
                )
            )
            # 3. Culinary Viability Request
            requests.append(
                createGeminiBatchRequest(
                    f"{partial_id2}_culinary_viability",
                    model_name,
                    developer_prompt=CULINARY_VIABILITY_PROMPT,
                    user_prompt=output_to_eval,
                )
            )

    # breakpoint()
    # Save requests in a JSONL file (1 line per request) in output_filepath
    with open(output_filepath, "w", encoding="utf-8") as f:
        for request in requests:
            f.write(json.dumps(request) + "\n")

    return output_filepath


def sendRequestsOpenAI(requests_file):
    client = OpenAI()

    batch_input_file = client.files.create(
        file=open(requests_file, "rb"), purpose="batch"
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


def sendRequestsGemini(requests_file, model_name, display_name):
    client = genai.Client()
    # Upload the file to the File API
    uploaded_file = client.files.upload(
        file=requests_file,
        config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
    )

    print(f"Uploaded file: {uploaded_file.name}")

    file_batch_job = client.batches.create(
        model=model_name,
        src=uploaded_file.name,
        config={
            "display_name": display_name,
        },
    )

    print(f"Created batch job: {file_batch_job.name}")


def monitorBatchGemini(batch_id):
    client = genai.Client()
    print(f"Polling status for job: {batch_id}")
    batch_job = client.batches.get(name=batch_id)

    print(
        f"Current state for batch {batch_id}: {batch_job.state.name}\nOther info={batch_job}"
    )


def list_batches():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    batches = client.batches.list()
    print(batches)


def monitorBatchOpenAI(batch_id):
    client = OpenAI()
    batch_status = client.batches.retrieve(batch_id)
    print(batch_status)
    return batch_status


def saveBatchResultsOpenAI(file_id, output_filepath):
    client = OpenAI()
    file_response = client.files.content(file_id)
    # breakpoint()
    # print(file_response.text)

    with open(output_filepath, "w", encoding="utf-8") as f:
        for response in file_response.text.split("\n"):
            f.write(response + "\n")

    return output_filepath


def saveBatchResultsGemini(file_id, output_filepath):
    client = genai.Client()
    file_content = client.files.download(file=file_id)
    # Process file_content (bytes) as needed
    file_content_decoded = file_content.decode("utf-8")

    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write(file_content_decoded)


# def process_and_save_results(file_path, output_path="fusion_results.jsonl"):
#     with open(file_path, "r") as f:
#         text_block = f.read()

#     # 3. Parse JSONL content into a list of dictionaries
#     results = []
#     # file_response.text contains the raw JSONL string
#     for line in text_block.strip().split("\n"):
#         if not line:
#             continue

#         data = json.loads(line)

#         # Extract the specific model response for convenience
#         # This assumes a standard Chat Completion structure
#         custom_id = data.get("custom_id")
#         mo = re.match(r"fusion_recipes_(.+)_(.+)\.json", custom_id)
#         cuisine_a = mo.group(1) if mo else None
#         cuisine_b = mo.group(2) if mo else None
#         response_body = data.get("response", {}).get("body", {})

#         # Pulling the content of the message
#         message_content = next(
#             (
#                 op
#                 for op in response_body.get("output", {"type": None})
#                 if op.get("type") == "message"
#             )
#         )["content"][0]["text"]

#         parsed_message_content = parse_fusion_recipes(message_content)

#         results.append(
#             {
#                 "cuisine_a": cuisine_a,
#                 "cuisine_b": cuisine_b,
#                 "raw_response": message_content,
#                 "fusion_result_json": parsed_message_content,
#             }
#         )

#         # breakpoint()

#     # 4. Save the structured results to a JSONL file
#     with open(output_path, "w") as f:
#         for entry in results:
#             f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "llama_8b_finetuned_parsed.json"
    OUTPUT_FILENAME = "chatgpt5mini_evalreq_gemini25flash.jsonl"
    REQUESTS_FILEPATH = os.path.join(FOLDER_PATH, OUTPUT_FILENAME)
    RESPONSES_FILEPATH = os.path.join(
        FOLDER_PATH, re.sub("evalreq", "evalres", OUTPUT_FILENAME)
    )
    print(f"{OUTPUT_FILENAME}")

    # with open(os.path.join(FOLDER_PATH, INPUT_FILENAME), "r", encoding="utf-8") as f:
    #     datapoints = json.load(f)

    # createAndSaveTeacherBatchRequests(
    #     datapoints=datapoints,
    #     model_name="gemini-2.5-flash",
    #     partial_id="chatgpt5mini_gemini25flash",
    #     output_filepath=os.path.join(FOLDER_PATH, OUTPUT_FILENAME),
    # )

    # createAndSaveTeacherBatchRequests(
    #     datapoints=datapoints,
    #     model_name="gpt-5-mini",
    #     partial_id="chatgpt5mini_gpt5mini",
    #     output_filepath=os.path.join(FOLDER_PATH, OUTPUT_FILENAME),
    # )

    # sendRequestsOpenAI(REQUESTS_FILEPATH)
    # sendRequestsGemini(
    #     REQUESTS_FILEPATH,
    #     model_name="gemini-2.5-flash",
    #     display_name=OUTPUT_FILENAME,
    # )

    # monitorBatchGemini("batches/ua06pmyru09mp73rnswb31gqorzfgbw24xw2")
    # batch_status = monitorBatchOpenAI("batch_69f1ead4a9988190a9313b745376ac9c")

    # saveBatchResultsOpenAI(batch_status.output_file_id, RESPONSES_FILEPATH)
    # saveBatchResultsGemini(
    #     "files/batch-vsnn6wpvqvf34wzis6i1lvegt8y9ui4jbe34", RESPONSES_FILEPATH
    # )
