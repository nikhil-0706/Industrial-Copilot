class ConfidenceCalculator:

    def calculate(self, documents):

        if not documents:
            return {
                "score": 0,
                "level": "Low"
            }

        top = documents[0]

        retrieval = top.get("retrieval_score", 0)
        rerank = top.get("rerank_score", 0)

        # Normalize rerank score (approximate)
        rerank = max(0, min(rerank / 10, 1))

        confidence = (
            retrieval * 0.6 +
            rerank * 0.4
        )

        confidence = round(confidence * 100, 1)

        if confidence >= 85:
            level = "High"
        elif confidence >= 60:
            level = "Medium"
        else:
            level = "Low"

        return {
            "score": confidence,
            "level": level
        }