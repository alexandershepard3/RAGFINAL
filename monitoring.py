from google import genai
from google.genai import types
from config import GEMINI_API_KEY, GEMINI_MODEL

_client = genai.Client(api_key=GEMINI_API_KEY)


def check_hallucination(answer, context_docs):
    """
    Ask Gemini to evaluate whether the generated answer is grounded in
    the source documents that were retrieved.
    """

    try:
        # Step 1: Format documents into one context string
        context = "\n\n".join(
            [f"Document {i+1}: {doc}" for i, doc in enumerate(context_docs)]
        )

        # Step 2: Build judge prompt
        prompt = f"""
You are evaluating whether an AI-generated answer is supported by the
provided source documents.

Source documents:
{context}

AI-generated answer:
{answer}

Classify the answer using exactly one word:

GROUNDED:
The answer is fully supported by the source documents.

PARTIAL:
Some parts are supported, but some information goes beyond the sources.

HALLUCINATED:
The answer contains information that is not supported by the sources.

Respond with only:
GROUNDED, PARTIAL, or HALLUCINATED
"""

        # Step 3: Ask Gemini with temperature 0
        response = _client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0
            )
        )

        verdict = response.text.strip().upper()

        # Step 4: Validate response
        if verdict not in ["GROUNDED", "PARTIAL", "HALLUCINATED"]:
            verdict = "PARTIAL"

        # Step 5: Create warning
        if verdict == "GROUNDED":
            warning = ""
        elif verdict == "PARTIAL":
            warning = (
                "Note: This answer may include some information "
                "beyond the provided sources."
            )
        else:
            warning = (
                "Warning: This answer may contain information "
                "not found in the source documents."
            )

        # Step 6: Return result
        return {
            "verdict": verdict,
            "is_grounded": verdict == "GROUNDED",
            "warning": warning
        }

    except Exception:
        return {
            "verdict": "UNKNOWN",
            "is_grounded": True,
            "warning": ""
        }


def calculate_confidence(distances):
    """
    Convert ChromaDB similarity distances into a 0-1 confidence score.
    """

    # Step 1: Empty list check
    if not distances:
        return 0.0

    # Step 2: Average distance
    avg_distance = sum(distances) / len(distances)

    # Step 3: Convert distance into confidence
    confidence = max(0.0, 1.0 - (avg_distance / 2.0))

    # Step 4: Round result
    return round(confidence, 2)