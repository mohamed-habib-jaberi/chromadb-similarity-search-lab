"""Search examples from the supplied IBM lab."""

def perform_book_search(collection):
    print('=== Book Similarity Search ===')
    print('\n1. Finding magical fantasy adventures:')
    results = collection.query(query_texts=['magical fantasy adventure with friendship and courage'], n_results=3)
    # A smaller cosine distance indicates a more similar result.
    for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
        metadata = results['metadatas'][0][i]
        print(f"  {i + 1}. {metadata['title']} by {metadata['author']} - Distance: {distance:.4f}")
    print('\n=== Metadata Filtering ===')
    print('\n2. Finding Fantasy and Science Fiction books:')
    results = collection.get(where={'genre': {'$in': ['Fantasy', 'Science Fiction']}})
    for (i, doc_id) in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['genre']} ({metadata['rating']}★)")
    print('\n3. Finding highly-rated books (4.3+):')
    results = collection.get(where={'rating': {'$gte': 4.3}})
    for (i, doc_id) in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['rating']}★")
    print('\n=== Combined Search ===')
    print('\n4. Finding highly-rated dystopian books:')
    results = collection.query(query_texts=['dystopian society control oppression future'], n_results=3, where={'rating': {'$gte': 4.0}})
    for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
        metadata = results['metadatas'][0][i]
        print(f"  {i + 1}. {metadata['title']} ({metadata['year']}) - {metadata['rating']}★")
        print(f'     Distance: {distance:.4f}')
