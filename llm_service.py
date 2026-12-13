from transformers import pipeline

class LocalHuggingFaceLLM:
    """Local LLM; first run downloads the model. No OpenAI API key is required."""
    def __init__(self, model_name="google/flan-t5-base"):
        print(f"Loading local LLM {model_name}; first run may take several minutes...")
        self.generator = pipeline(
            "text2text-generation",
            model=model_name,
            device=-1,  # CPU
        )

    def generate_answer(self, question, context):
        prompt = f"""
You are a company policy assistant.
Answer only using the policy context below.
If the context does not contain the answer, say:
"I could not find this information in the provided policy document."
Do not invent policy details.

Policy context:
{context}

Question: {question}
Answer:
"""
        output = self.generator(
            prompt, max_new_tokens=180, do_sample=False, truncation=True
        )
        return output[0]["generated_text"].strip()
