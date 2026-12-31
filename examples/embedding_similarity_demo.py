
from src.embeddings import generate_embeddings

from sentence_transformers import util


sentences = [
    "I love learning artificial intelligence.",
    "I enjoy studying AI.",
    "The weather is very cold today."
]

vectors = generate_embeddings(sentences)

similarity_1 = util.cos_sim(
    vectors[0],
    vectors[1]
)

similarity_2 = util.cos_sim(
    vectors[0],
    vectors[2]
)

print("Similarity between sentence 1 and 2:")
print(similarity_1.item())

print("\nSimilarity between sentence 1 and 3:")
print(similarity_2.item())
