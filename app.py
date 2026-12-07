"""Launch the local Gradio interface for employee and book searches."""
print("Loading Gradio interface...", flush=True)
import gradio as gr

from lab_search.data_loader import load_records
from lab_search.interactive import search_books, search_employees

MODES = ["Semantic search", "Metadata filters", "Combined search"]


def employee_search(*args):
    try:
        return search_employees(*args)
    except Exception as error:
        raise gr.Error(str(error)) from error


def book_search(*args):
    try:
        return search_books(*args)
    except Exception as error:
        raise gr.Error(str(error)) from error


def build_app():
    employees = load_records("employees.json")
    books = load_records("books.json")
    with gr.Blocks(title="ChromaDB Similarity Search Lab") as demo:
        gr.Markdown("# ChromaDB Similarity Search Lab\nExplore 15 employee profiles and 8 books.")
        gr.Markdown("Choose semantic search, exact metadata filters, or combine both. "
                    "Semantic search ignores the filter controls; metadata mode ignores the query. "
                    "The first search loads the embedding model and may take a moment.")
        with gr.Tab("Employees"):
            query = gr.Textbox(label="Search query", value="Python developer with web development experience")
            with gr.Row():
                mode = gr.Dropdown(MODES, value="Combined search", label="Search mode")
                limit = gr.Slider(1, 15, value=3, step=1, label="Top results (semantic / combined)")
            with gr.Row():
                department = gr.Dropdown(["All"] + sorted({r["department"] for r in employees}), value="All", label="Department")
                location = gr.Dropdown(["All"] + sorted({r["location"] for r in employees}), value="All", label="Location")
                experience = gr.Slider(0, 20, value=0, step=1, label="Minimum experience (years)")
            button = gr.Button("Search employees", variant="primary")
            status = gr.Textbox(label="Search status", interactive=False)
            output = gr.Dataframe(headers=["ID", "Name", "Role", "Department", "Experience", "Location", "Distance", "Description"], interactive=False, label="Results")
            inputs = [query, mode, limit, department, location, experience]
            button.click(employee_search, inputs, [output, status], api_name="search_employees", concurrency_limit=1, concurrency_id="chroma_search")
            gr.Examples([
                ["Python developer with web development experience", "Semantic search", 3, "All", "All", 0],
                ["team leader manager with experience", "Combined search", 3, "Engineering", "All", 8],
                ["", "Metadata filters", 3, "Engineering", "All", 10],
            ], inputs, label="Employee examples")
        with gr.Tab("Books"):
            query = gr.Textbox(label="Search query", value="magical fantasy adventure with friendship and courage")
            with gr.Row():
                mode = gr.Dropdown(MODES, value="Combined search", label="Search mode")
                limit = gr.Slider(1, 8, value=3, step=1, label="Top results (semantic / combined)")
                genre = gr.Dropdown(["All"] + sorted({r["genre"] for r in books}), value="All", label="Genre")
                rating = gr.Slider(0, 5, value=0, step=0.1, label="Minimum rating")
            button = gr.Button("Search books", variant="primary")
            status = gr.Textbox(label="Search status", interactive=False)
            output = gr.Dataframe(headers=["ID", "Title", "Author", "Genre", "Year", "Rating", "Distance", "Description"], interactive=False, label="Results")
            inputs = [query, mode, limit, genre, rating]
            button.click(book_search, inputs, [output, status], api_name="search_books", concurrency_limit=1, concurrency_id="chroma_search")
            gr.Examples([
                ["magical fantasy adventure with friendship and courage", "Semantic search", 3, "All", 0],
                ["dystopian society control oppression future", "Combined search", 3, "Dystopian", 4],
                ["", "Metadata filters", 3, "Fantasy", 4.3],
            ], inputs, label="Book examples")
    return demo


if __name__ == "__main__":
    build_app().queue().launch(server_name="127.0.0.1", share=False)
