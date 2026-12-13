import os
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from crewai.rag.embeddings.providers.custom.embedding_callable import CustomEmbeddingFunction

load_dotenv()

class NVIDAIEmbeddingAdapter(CustomEmbeddingFunction):
    def __init__(self,
                 model:str| None = None,
                 nvidia_api_key:str | None=None,
                 **kwargs
                 ):

        
        model = os.getenv("EMBEDDING_MODEL")
        api_key = nvidia_api_key or os.getenv('NVIDIA_API')


        if not model:
            raise ValueError("NVIDIA embedding model is not configured")
        if not api_key:
            raise ValueError("NVIDIA_API is missing from environment")

        self.embedder = NVIDIAEmbeddings(
            model=model,
            nvidia_api_key= api_key
        )
    def __call__(self, input):
        """Generate document embedding using NVIDIA"""
        return self.embedder.embed_documents(input)
    
    def embed_query(self, input):
        """Generate query embedding using NVIDIA."""
        return self.embedder.embed_query(input[0])

