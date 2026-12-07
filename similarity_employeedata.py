"""Launch the employees lab example."""
import sys

print(f"Python {sys.version.split()[0]} — loading project modules...", flush=True)
from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_employees
from lab_search.employees import perform_advanced_search


def main():
    print("Loading dataset...", flush=True)
    records = load_records("employees.json")
    collection = create_collection("employee_collection", "A collection for storing employees data")
    print(f"Collection created: {collection.name}")
    ids, documents, metadatas = prepare_employees(records)
    # Store IDs, documents, and metadata; Chroma generates embeddings automatically.
    print("Generating document embeddings and adding records...", flush=True)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print("Collection contents:")
    print(f"Number of documents: {collection.count()}")
    print("Running employee searches...", flush=True)
    perform_advanced_search(collection)


if __name__ == "__main__":
    main()
