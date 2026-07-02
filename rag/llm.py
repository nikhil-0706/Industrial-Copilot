import ollama

from config import LLM_MODEL
from rag.prompt_builder import PromptBuilder


class LLM:

    def __init__(self):

        print("=" * 60)
        print("Initializing LLM...")
        print(f"Model : {LLM_MODEL}")
        print("=" * 60)

        self.prompt_builder = PromptBuilder()


    def ask(
        self,
        question,
        context,
        history=""
    ):

        prompt = self.prompt_builder.build_prompt(
            question=question,
            context=context,
            history=history
        )

        response = ollama.chat(

            model=LLM_MODEL,

            messages=[

                {
                    "role": "user",
                    "content": prompt
                }

            ]

        )

        return response["message"]["content"]


if __name__ == "__main__":

    llm = LLM()

    history = """
Conversation 1

User:
How do I lubricate a bearing?

Assistant:
Fill the bearing completely with grease.
"""

    context = """
Page 178

Lubricate every 1000 operating hours.
Inspect seals before lubrication.
"""

    answer = llm.ask(

        question="How often should I do it?",

        context=context,

        history=history

    )

    print("\nAnswer:\n")
    print(answer)