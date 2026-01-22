import json
import random


def generate_mock_data(num_samples=100):
    topics = [
        "Budget Review",
        "Q3 Hiring",
        "Project Phoenix",
        "Office Relocation",
        "Tech Stack Upgrade",
    ]
    results = ["Approved", "Delayed", "Under Review", "Needs more data", "Rejected"]

    dataset = []

    for _ in range(num_samples):
        topic = random.choice(topics)
        status = random.choice(results)
        owner = random.choice(["Alice", "Bob", "Charlie", "Diana"])

        # 1. Create a "messy" input transcript
        transcript = (
            f"We met today to discuss the {topic}. {owner} presented the slides. "
            f"There was a lot of back and forth, but eventually, we decided it is {status}. "
            "We should probably follow up next Tuesday."
        )

        # 2. Create the "clean" expected output
        summary = f"TOPIC: {topic}\nSTATUS: {status}\nOWNER: {owner}\nACTION: Follow up next Tuesday."

        # 3. Format into Harmony Messages
        entry = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a corporate secretary. Summarize transcripts into key points.",
                },
                {"role": "user", "content": f"Summarize this: {transcript}"},
                {"role": "assistant", "content": summary},
            ]
        }
        dataset.append(entry)

    # Save to JSONL
    with open("test_data.jsonl", "w") as f:
        for entry in dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"Successfully generated {num_samples} samples in test_data.jsonl")


if __name__ == "__main__":
    generate_mock_data()
