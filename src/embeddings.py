
from sentence_transformers import SentenceTransformer
from functools import lru_cache


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    """Load the model on first embedding request, then reuse it in this process."""
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts):
    """
    Convert a list of text chunks into numerical vectors.
    """

    if not texts:
        raise ValueError("No text provided for embedding generation.")

    embeddings = _get_model().encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings
