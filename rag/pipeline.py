from rag.hybrid_retriever import HybridRetriever
from rag.reranker import Reranker
from rag.llm import LLM
from rag.memory import ConversationMemory
from rag.history_rewriter import HistoryRewriter
from rag.confidence import ConfidenceCalculator


class RAGPipeline:

    def __init__(self):

        print("=" * 70)
        print("Initializing Complete RAG Pipeline")
        print("=" * 70)

        print("\nLoading Retriever...")
        self.retriever = HybridRetriever()
        print("Retriever Loaded!")

        print("\nLoading Reranker...")
        self.reranker = Reranker()
        print("Reranker Loaded!")

        print("\nLoading LLM...")
        self.llm = LLM()
        print("LLM Loaded!")

        print("\nLoading Conversation Memory...")
        self.memory = ConversationMemory()
        print("Memory Loaded!")

        print("\nLoading History Rewriter...")
        self.history_rewriter = HistoryRewriter()
        print("History Rewriter Loaded!")

        print("\nLoading Confidence Calculator...")
        self.confidence = ConfidenceCalculator()
        print("Confidence Calculator Loaded!")

        print("\nPipeline Ready!")
        print("=" * 70)

    def ask(self, question):

        print("\nStep 1 : Loading Conversation History...")

        history = self.memory.build_history()

        print("\nStep 2 : Rewriting Question...")

        rewritten_question = self.history_rewriter.rewrite(
            question,
            history
        )

        print(f"\nOriginal Question : {question}")
        print(f"Rewritten Question: {rewritten_question}")

        print("\nStep 3 : Retrieving Documents...")

        retrieved = self.retriever.search(
            rewritten_question
        )

        print("\nStep 4 : Reranking Documents...")

        reranked = self.reranker.rerank(
            rewritten_question,
            retrieved
        )

        print("\nStep 5 : Calculating Confidence...")

        confidence = self.confidence.calculate(
            reranked
        )

        print("\nStep 6 : Building Context...")

        context = self.retriever.build_context(
            reranked
        )

        print("\nStep 7 : Asking LLM...")

        answer = self.llm.ask(
            question=question,
            context=context,
            history=history
        )

        print("\nStep 8 : Saving Conversation...")

        self.memory.add(
            question,
            answer
        )

        return answer, reranked, confidence


if __name__ == "__main__":

    rag = RAGPipeline()

    while True:

        question = input("\nQuestion : ")

        if question.lower() == "exit":
            break

        if question.lower() == "clear":

            rag.memory.clear()

            print("\nConversation Memory Cleared!")

            continue

        answer, docs, confidence = rag.ask(question)

        print("\n")
        print("=" * 70)
        print("FINAL ANSWER")
        print("=" * 70)

        print(answer)

        print("\n")
        print("=" * 70)
        print("CONFIDENCE")
        print("=" * 70)

        print(f"Confidence Score : {confidence['score']}%")
        print(f"Confidence Level : {confidence['level']}")

        print("\n")
        print("=" * 70)
        print("SOURCES")
        print("=" * 70)

        for doc in docs:

            print(
                f"Chunk ID : {doc['chunk_id']} | "
                f"Page : {doc['page']} | "
                f"Retrieval : {doc.get('retrieval_score', 0):.3f} | "
                f"BM25 : {doc.get('bm25_score', 0):.3f} | "
                f"Rerank : {doc.get('rerank_score', 0):.3f}"
            )