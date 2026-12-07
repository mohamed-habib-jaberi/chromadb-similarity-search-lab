"""Build the lab text descriptions and filtering metadata."""


def prepare_employees(employees):
    documents = []
    for employee in employees:
        document = f"{employee['role']} with {employee['experience']} years of experience in {employee['department']}. "
        document += f"Skills: {employee['skills']}. Located in {employee['location']}. "
        document += f"Employment type: {employee['employment_type']}."
        documents.append(document)
    # Select structured attributes to retain for display and exact filtering.
    keys = ("name", "department", "role", "experience", "location", "employment_type")
    return ([r["id"] for r in employees], documents,
            [{key: r[key] for key in keys} for r in employees])


def prepare_books(books):
    documents = []
    for book in books:
        document = f"{book['title']} by {book['author']}. {book['description']} "
        document += f"Themes: {book['themes']}. Setting: {book['setting']}. "
        document += f"Genre: {book['genre']} published in {book['year']}."
        documents.append(document)
    keys = ("title", "author", "genre", "year", "rating", "pages")
    return ([r["id"] for r in books], documents,
            [{key: r[key] for key in keys} for r in books])
