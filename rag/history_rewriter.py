import ollama

from config import LLM_MODEL


class HistoryRewriter:

    def __init__(self):

        print("=" * 60)
        print("Initializing History Rewriter...")
        print("=" * 60)

        self.model = LLM_MODEL

    def rewrite(self, question, history):

        # No history → return original question
        if history.strip() == "":
            return question

        prompt = f"""
You are an Industrial Maintenance AI Assistant.

Your task is to rewrite the user's latest question into a complete,
standalone question.

Rules:
1. Use the conversation history only to resolve references.
2. Replace words like:
   - it
   - this
   - that
   - they
   - them
3. Do NOT answer the question.
4. Return ONLY the rewritten question.
5. If the question is already complete,
   return it unchanged.

Conversation History:
{history}

Current Question:
{question}

Standalone Question:
"""

        response = ollama.chat(

            model=self.model,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]

        )

        rewritten = response["message"]["content"].strip()

        return rewritten


if __name__ == "__main__":

    history = """
User:
How do I lubricate a bearing?

Assistant:
Fill the bearing completely with grease.
"""

    question = "How often should I do it?"

    rewriter = HistoryRewriter()

    rewritten = rewriter.rewrite(
        question,
        history
    )

    print("\nOriginal Question:")
    print(question)

    print("\nRewritten Question:")
    print(rewritten)