"""Launch the books lab example."""
import sys

print(f"Python {sys.version.split()[0]} — loading project modules...", flush=True)
from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_books
from lab_search.books import perform_book_search


def main():
    print("Loading dataset...", flush=True)
    records = load_records("books.json")
    collection = create_collection("book_collection", "A collection for storing books data")
    print(f"Collection created: {collection.name}")
    ids, documents, metadatas = prepare_books(records)
    # Store IDs, documents, and metadata; Chroma generates embeddings automatically.
    print("Generating document embeddings and adding records...", flush=True)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print("Collection contents:")
    print(f"Number of documents: {collection.count()}")
    print("Running book searches...", flush=True)
    perform_book_search(collection)


if __name__ == "__main__":
    main()
