import ollama

from config import LLM_MODEL


class QueryExpander:

    def __init__(self):

        print("=" * 60)
        print("Initializing Query Expander...")
        print("=" * 60)

        self.model = LLM_MODEL

    def expand(self, question):

        prompt = f"""
You are an expert Industrial Maintenance Engineer.

Rewrite the following user question into 3 different search queries.

Rules:
- Keep the same meaning.
- Use industrial maintenance terminology.
- Make each query short and suitable for document retrieval.
- Return ONLY the queries.
- One query per line.

Question:
{question}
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

        queries = [
            line.strip("- ").strip()
            for line in response["message"]["content"].split("\n")
            if line.strip()
        ]

        # Add original question if not already present
        if question not in queries:
            queries.insert(0, question)

        # Remove duplicates while preserving order
        queries = list(dict.fromkeys(queries))

        return queries


if __name__ == "__main__":

    expander = QueryExpander()

    question = "How do I grease a bearing?"

    expanded_queries = expander.expand(question)

    print("\nExpanded Queries")
    print("=" * 60)

    for i, q in enumerate(expanded_queries, start=1):
        print(f"{i}. {q}")