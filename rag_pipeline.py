from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from llm_service import LocalHuggingFaceLLM

class PolicyRAG:
    def __init__(self, pdf_path, chunk_size=250, chunk_overlap=50, top_k=3):
        self.pdf_path = Path(pdf_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.documents = []
        self.chunks = []
        self.chunk_texts = []
        self.chunk_vectors = None

        # Use this SAME embedding model for PDF chunks and user questions.
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.llm = LocalHuggingFaceLLM()

    def load_documents(self):
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        loader = PyPDFLoader(str(self.pdf_path))
        self.documents = loader.load()
        if not self.documents:
            raise ValueError("No text extracted. Check whether the PDF is searchable.")
        print(f"Loaded {len(self.documents)} PDF page(s).")
        return self.documents

    def split_documents(self):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.chunks = splitter.split_documents(self.documents)
        if not self.chunks:
            raise ValueError("No chunks created from the PDF.")
        self.chunk_texts = [chunk.page_content for chunk in self.chunks]
        print(f"Created {len(self.chunks)} chunk(s).")
        return self.chunks

    def create_embeddings(self):
        # As in the workshop: embed chunk text; keep metadata separately.
        self.chunk_vectors = np.asarray(
            self.embeddings.embed_documents(self.chunk_texts), dtype=np.float32
        )
        print("Embedding count:", len(self.chunk_vectors))
        print("Embedding dimensions:", self.chunk_vectors.shape[1])
        return self.chunk_vectors

    def ingest(self):
        self.load_documents()
        self.split_documents()
        self.create_embeddings()

    def find_relevant_chunks(self, question):
        if self.chunk_vectors is None:
            raise RuntimeError("Call ingest() before asking questions.")

        query_vector = np.asarray(
            self.embeddings.embed_query(question), dtype=np.float32
        ).reshape(1, -1)

        # Cosine similarity ranks each PDF chunk against the question.
        scores = cosine_similarity(query_vector, self.chunk_vectors)[0]
        ranked_indexes = np.argsort(scores)[::-1][:self.top_k]

        results = []
        for index in ranked_indexes:
            results.append({
                "score": float(scores[index]),
                "content": self.chunks[index].page_content,
                "metadata": self.chunks[index].metadata,
            })
        return results

    def ask(self, question):
        matches = self.find_relevant_chunks(question)
        context = "\n\n".join(
            f"[Page {item['metadata'].get('page', 0) + 1}]\n{item['content']}"
            for item in matches
        )
        return self.llm.generate_answer(question, context)
