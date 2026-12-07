"""Search examples from the supplied IBM lab."""

def perform_advanced_search(collection):
    try:
        print('=== Similarity Search Examples ===')
        print('\n1. Searching for Python developers:')
        query_text = 'Python developer with web development experience'
        results = collection.query(query_texts=[query_text], n_results=3)
        print(f"Query: '{query_text}'")
        # A smaller cosine distance indicates a more similar result.
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     Role: {metadata['role']}, Department: {metadata['department']}")
            print(f'     Document: {document[:100]}...')
        print('\n2. Searching for leadership and management roles:')
        query_text = 'team leader manager with experience'
        results = collection.query(query_texts=[query_text], n_results=3)
        print(f"Query: '{query_text}'")
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     Role: {metadata['role']}, Experience: {metadata['experience']} years")
        print('\n=== Metadata Filtering Examples ===')
        print('\n3. Finding all Engineering employees:')
        results = collection.get(where={'department': 'Engineering'})
        print(f"Found {len(results['ids'])} Engineering employees:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['role']} ({metadata['experience']} years)")
        print('\n4. Finding employees with 10+ years experience:')
        results = collection.get(where={'experience': {'$gte': 10}})
        print(f"Found {len(results['ids'])} senior employees:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['role']} ({metadata['experience']} years)")
        print('\n5. Finding employees in California:')
        results = collection.get(where={'location': {'$in': ['San Francisco', 'Los Angeles']}})
        print(f"Found {len(results['ids'])} employees in California:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['location']}")
        print('\n=== Combined Search: Similarity + Metadata Filtering ===')
        print('\n6. Finding senior Python developers in major tech cities:')
        query_text = 'senior Python developer full-stack'
        results = collection.query(query_texts=[query_text], n_results=5, where={'$and': [{'experience': {'$gte': 8}}, {'location': {'$in': ['San Francisco', 'New York', 'Seattle']}}]})
        print(f"Query: '{query_text}' with filters (8+ years, major tech cities)")
        print(f"Found {len(results['ids'][0])} matching employees:")
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     {metadata['role']} in {metadata['location']} ({metadata['experience']} years)")
            print(f'     Document snippet: {document[:80]}...')
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            print(f'No documents found similar to "{query_text}"')
            return
        print(f'Top 3 similar documents to "{query_text}":')
        for i in range(min(3, len(results['ids'][0]))):
            doc_id = results['ids'][0][i]
            score = results['distances'][0][i]
            text = results['documents'][0][i]
            if not text:
                print(f' - ID: {doc_id}, Text: "Text not available", Score: {score:.4f}')
            else:
                print(f' - ID: {doc_id}, Text: "{text}", Score: {score:.4f}')
    except Exception as error:
        print(f'Error in advanced search: {error}')
