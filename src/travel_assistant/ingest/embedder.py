"""Turn text into vectors with a local multilingual embedding model.

The same model must be used for documents (at indexing time) and for
questions (at search time), otherwise the vectors are not comparable.
"""
from functools import cached_property

MODELS = {
    # short name   -> (Hugging Face model id, needs e5-style prefixes)
    "bge-m3":   ("BAAI/bge-m3", False),
    "e5-small": ("intfloat/multilingual-e5-small", True),
}


class Embedder:
    def __init__(self, short_name="bge-m3", batch_size=16):
        if short_name not in MODELS:
            raise ValueError(f"unknown model {short_name!r}, choose from {list(MODELS)}")
        self.short_name = short_name
        self.model_id, self.uses_prefixes = MODELS[short_name]
        self.batch_size = batch_size

    @cached_property
    def model(self):
        # imported here so other code can use this module without loading torch
        import torch
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = SentenceTransformer(self.model_id, device=device)
        model.max_seq_length = 512        # our chunks are well under this
        return model

    @property
    def dim(self):
        # newer sentence-transformers renamed this method; support both
        get_dim = getattr(self.model, "get_embedding_dimension", None) \
            or self.model.get_sentence_embedding_dimension
        return get_dim()

    def embed_documents(self, texts, show_progress=True):
        if self.uses_prefixes:            # e5 models were trained with these
            texts = [f"passage: {t}" for t in texts]
        vectors = self.model.encode(texts, batch_size=self.batch_size,
                                    normalize_embeddings=True,
                                    show_progress_bar=show_progress)
        return vectors.tolist()

    def embed_query(self, text):
        if self.uses_prefixes:
            text = f"query: {text}"
        return self.model.encode(text, normalize_embeddings=True).tolist()