"""Shared Chroma and embedding configuration."""

MODEL_NAME = "all-MiniLM-L6-v2"


def create_collection(name, description):
    print("Importing Chroma DB...", flush=True)
    import chromadb
    from chromadb.utils import embedding_functions

    print("Loading SentenceTransformer model (first run may download files)...", flush=True)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    # Create an in-memory client; data is not persisted between script runs.
    print("Creating the in-memory Chroma collection...", flush=True)
    client = chromadb.Client()
    return client.create_collection(
        name=name,
        metadata={"description": description},
        embedding_function=ef,
        configuration={"hnsw": {"space": "cosine"}},
    )
