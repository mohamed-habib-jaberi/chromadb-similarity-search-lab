"""Reusable search operations for the interactive interface."""
from functools import lru_cache

from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_books, prepare_employees


@lru_cache(maxsize=2)
def get_collection(dataset):
    records = load_records(f"{dataset}.json")
    prepare = prepare_employees if dataset == "employees" else prepare_books
    collection = create_collection(f"{dataset}_interactive", f"Interactive {dataset} search")
    ids, documents, metadatas = prepare(records)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def search(dataset, query, mode, limit, conditions):
    collection = get_collection(dataset)
    where = None
    if mode != "Semantic search" and conditions:
        where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    candidates = collection.get(**({"where": where} if where else {}))
    if not candidates["ids"]:
        return [], "No records match these filters."
    if mode == "Metadata filters":
        records = zip(candidates["ids"], candidates["documents"], candidates["metadatas"])
        matches = [(doc_id, document, metadata, None) for doc_id, document, metadata in records]
        return matches, f"{len(matches)} records match the filters. No similarity ranking."
    if not query.strip():
        raise ValueError("Enter a query for semantic search.")
    results = collection.query(
        query_texts=[query.strip()], n_results=min(int(limit), len(candidates["ids"])),
        **({"where": where} if where else {}),
    )
    matches = list(zip(results["ids"][0], results["documents"][0],
                       results["metadatas"][0], results["distances"][0]))
    return matches, f"{len(matches)} results. Lower cosine distance means greater similarity."


def search_employees(query, mode, limit, department, location, experience):
    conditions = [{"experience": {"$gte": int(experience)}}]
    if department != "All":
        conditions.append({"department": department})
    if location != "All":
        conditions.append({"location": location})
    matches, status = search("employees", query, mode, limit, conditions)
    rows = [[doc_id, m["name"], m["role"], m["department"], m["experience"],
             m["location"], round(distance, 4) if distance is not None else None, document]
            for doc_id, document, m, distance in matches]
    return rows, status


def search_books(query, mode, limit, genre, rating):
    conditions = [{"rating": {"$gte": float(rating)}}]
    if genre != "All":
        conditions.append({"genre": genre})
    matches, status = search("books", query, mode, limit, conditions)
    rows = [[doc_id, m["title"], m["author"], m["genre"], m["year"], m["rating"],
             round(distance, 4) if distance is not None else None, document]
            for doc_id, document, m, distance in matches]
    return rows, status
