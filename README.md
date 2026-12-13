# Smart AI Policy Assistant — PyCharm

This project follows the supplied workshop transcript's first RAG implementation:

1. Load PDF with LangChain `PyPDFLoader`.
2. Receive LangChain Document objects containing page text and metadata.
3. Split pages using `RecursiveCharacterTextSplitter`.
4. Use chunk size 250 and overlap 50 (the workshop example).
5. Create embeddings with Hugging Face `sentence-transformers/all-MiniLM-L6-v2`.
6. Embed the user's question with the SAME embedding model.
7. Calculate cosine similarity between the question and all chunk vectors.
8. Sort descending and retrieve the top 3 relevant chunks.
9. Send question + retrieved text context to a local Hugging Face LLM.
10. Print the answer in the console.

The transcript says vector database integration will be covered later, so this first version keeps vectors in memory and does not add Pinecone.

## Run in PyCharm

- Python 3.10 or 3.11 recommended.
- Open this extracted project folder in PyCharm.
- Configure a virtual environment.
- In PyCharm Terminal run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

- Put your searchable policy PDF in `documents/` and name it `company_policy.pdf`.
- $ cd <application-name>

	$ python -m venv venv

	$ venv\Scripts\activate

- Run `main.py`.                 -> For local in terminal
- Run `streamlit run streamlit_app.py`       ->To run on browser using local host : `https://localhost:8501`

The first run downloads the embedding model and `google/flan-t5-base`. Internet access and several GB of free disk/RAM may be needed. This is CPU-configured; inference can be slow.

## Notes

- `sentence-transformers/all-MiniLM-L6-v2` is used for both chunk and question embeddings, ensuring matching vector dimensions.
- Embeddings are used for retrieval only. The LLM receives retrieved text chunks, not the numeric vectors.
- Scanned image-only PDFs need OCR; PyPDFLoader extracts selectable PDF text.
- Answers are only as reliable as the source PDF. Use approved policy documents, not sample values, for real employee guidance.
# Smart-AI-Policy-Assistant
