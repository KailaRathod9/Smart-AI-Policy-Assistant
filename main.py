from pathlib import Path
from rag_pipeline import PolicyRAG

PDF_PATH = Path(__file__).resolve().parent / "documents" / "company_policy.pdf"

def main():
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        print("Add your policy PDF to documents/ and name it company_policy.pdf")
        return

    assistant = PolicyRAG(str(PDF_PATH), chunk_size=250, chunk_overlap=50, top_k=3)
    assistant.ingest()
    print("\nPolicy assistant ready. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print("\nAssistant:", assistant.ask(question))

if __name__ == "__main__":
    main()
