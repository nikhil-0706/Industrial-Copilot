import json
import os


class ConversationMemory:

    def __init__(self, memory_file="data/conversation_memory.json"):

        self.memory_file = memory_file
        self.history = []

        self.load()


    def add(self, question, answer):

        self.history.append(
            {
                "question": question,
                "answer": answer
            }
        )

        self.save()


    def get_history(self, last_n=3):

        return self.history[-last_n:]


    def build_history(self, last_n=3):

        history = self.get_history(last_n)

        if not history:
            return ""

        text = ""

        for i, item in enumerate(history, start=1):

            text += (
                f"Conversation {i}\n"
                f"User: {item['question']}\n"
                f"Assistant: {item['answer']}\n\n"
            )

        return text


    def clear(self):

        self.history = []

        self.save()


    def save(self):

        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)

        with open(self.memory_file, "w", encoding="utf-8") as f:

            json.dump(
                self.history,
                f,
                indent=4,
                ensure_ascii=False
            )


    def load(self):

        if os.path.exists(self.memory_file):

            with open(self.memory_file, "r", encoding="utf-8") as f:

                self.history = json.load(f)

        else:

            self.history = []