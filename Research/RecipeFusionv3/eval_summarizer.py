import os
import json
import pandas as pd


def getDeterministicEvaluations(evaluations_json):
    results_list = []
    for entry in evaluations_json:
        row = {}

        # 1. Extract Request Data
        req_data = entry.get("request_data", {})
        row["cuisine1"] = req_data.get("cuisine1")
        row["cuisine2"] = req_data.get("cuisine2")

        # Extract Validation Results
        val_results = entry.get("validation_results", {})

        # 2. Extract Format Validation
        format_val = val_results.get("format_validation", {})
        # Assuming missing_keys is a list, we take its length.
        # If it's already an integer, change this to: format_val.get("missing_keys", 0)
        row["format_missing_keys_count"] = len(format_val.get("missing_keys", []))
        row["format_jsons_parsed"] = format_val.get("jsons_parsed_successfully", 0)
        row["format_extra_stuff"] = format_val.get("extra_stuff", 0)

        # 3. Extract Recipe Validation properties
        recipe_val = val_results.get("recipe_validation", {})

        # Define the recipes we expect and the prefix we want for their columns
        recipe_mapping = {
            "RecipeA_JSON_parsed": "RecipeA",
            "RecipeB_JSON_parsed": "RecipeB",
            "RecipeFusion_JSON_parsed": "RecipeFusion",
        }

        for json_key, prefix in recipe_mapping.items():
            recipe_data = recipe_val.get(json_key, {})

            # Iterate through schema_validation, dag_validation, usage_validation
            for val_category, val_dict in recipe_data.items():
                if isinstance(val_dict, dict):
                    for key, value in val_dict.items():
                        # Handle lists (like unused_ingredients or error_log) by converting to strings
                        if isinstance(value, list):
                            value = ", ".join(str(v) for v in value) if value else None

                        # Create the flattened column name, e.g., "RecipeA_json_parsed"
                        column_name = f"{prefix}_{key}"
                        row[column_name] = value

        results_list.append(row)

    # Convert to Pandas DataFrame
    df = pd.DataFrame(results_list)

    return df


def getHeuristicEvaluations(evaluations_json):
    # This function would be similar to getDeterministicEvaluations but would extract the heuristic evaluation results instead.
    results_list = []
    for entry in evaluations_json:
        row = {}

        # 1. Extract Request Data
        req_data = entry.get("request_data", {})
        row["cuisine1"] = req_data.get("cuisine1")
        row["cuisine2"] = req_data.get("cuisine2")

        # Extract Validation Results
        eval_results = entry.get("evaluation_results", {})

        creativity_score = eval_results.get("creativity_evaluation", {}).get(
            "score", 0
        )  # Default to 0 if not found
        causal_realism_score = eval_results.get("causal_realism_evaluation", {}).get(
            "score", 0
        )
        culinary_viability_score = eval_results.get(
            "culinary_viability_evaluation", {}
        ).get("score", 0)

        row["creativity_score"] = creativity_score
        row["causal_realism_score"] = causal_realism_score
        row["culinary_viability_score"] = culinary_viability_score

        results_list.append(row)

    # Convert to Pandas DataFrame
    df = pd.DataFrame(results_list)

    return df


def summarizeEvaluations(deterministic_df, heuristic_df):
    # This function would take the two DataFrames and create a summary DataFrame that combines key insights from both.
    # For example, it could calculate average scores for each cuisine pair and compare them to the format validation results.
    summary_df = pd.merge(
        deterministic_df, heuristic_df, on=["cuisine1", "cuisine2"], how="outer"
    )

    summary_df["heuristic_average_score"] = summary_df[
        ["creativity_score", "causal_realism_score", "culinary_viability_score"]
    ].mean(axis=1)
    summary_df["format_average_score"] = summary_df[
        [
            "RecipeA_json_parsed",
            "RecipeB_json_parsed",
            "RecipeFusion_json_parsed",
            "RecipeA_is_dag",
            "RecipeB_is_dag",
            "RecipeFusion_is_dag",
        ]
    ].mean(axis=1)

    return summary_df


def getJSONFileContents(file_path):
    if not os.path.exists(file_path):
        print(f"Error: Could not find {file_path}")
        return None

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    DETERMINISTIC_EVALS_FILENAME = "evals_deterministic.json"
    HEURISTIC_EVALS_FILENAME = "evals_heuristic_gpt-5-mini.json"
    OUTPUT_FILENAME = "evals_summary.csv"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    deterministic_path = os.path.join(FOLDER_PATH, DETERMINISTIC_EVALS_FILENAME)
    heuristic_path = os.path.join(FOLDER_PATH, HEURISTIC_EVALS_FILENAME)

    deterministic_data = getJSONFileContents(deterministic_path)
    heuristic_data = getJSONFileContents(heuristic_path)

    deterministic_eval_df = getDeterministicEvaluations(deterministic_data)
    heuristic_eval_df = getHeuristicEvaluations(heuristic_data)

    summary_df = summarizeEvaluations(deterministic_eval_df, heuristic_eval_df)
    # Save to CSV for easy viewing
    output_path = os.path.join(FOLDER_PATH, OUTPUT_FILENAME)
    summary_df.to_csv(output_path, index=False)

    print(f"Successfully processed {len(summary_df)} records.")
    print(f"Summary saved to: {output_path}")

    # Optional: Display the first few rows in the console
    # print(df.head())
