from sentence_transformers import SentenceTransformer


class DocumentEmbedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", revision=None):
        try:
            self.model = SentenceTransformer(model_name, revision=revision, local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(model_name, revision=revision)

    def encode(self, texts):
        return self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
