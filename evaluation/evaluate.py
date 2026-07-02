import json

from rag.pipeline import RAGPipeline

rag = RAGPipeline()

with open(
    "evaluation/questions.json",
    "r",
    encoding="utf-8"
) as f:

    questions = json.load(f)

correct = 0

total = len(questions)

print("=" * 70)
print("Starting Evaluation")
print("=" * 70)

for item in questions:

    question = item["question"]

    expected = item["expected_page"]

    print("\nQuestion :", question)

    answer, docs = rag.ask(question)

    retrieved = docs[0]["page"]

    if retrieved == expected:

        correct += 1

        status = "Correct"

    else:

        status = "Wrong"

    print("Expected :", expected)

    print("Retrieved:", retrieved)

    print(status)

print("\n")

print("=" * 70)

print("Accuracy")

print(correct, "/", total)

print(f"{100*correct/total:.2f}%")

print("=" * 70)