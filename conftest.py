import sys
import os
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

# 让所有测试都能导入 backend 包
sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(autouse=True)
def mock_sentence_transformers():
    """Mock SentenceTransformer to avoid downloading models from HuggingFace."""
    def mock_encode(texts):
        # Return deterministic embeddings for testing
        # Use hash of text to generate consistent embeddings
        embeddings = []
        for text in texts:
            # Generate a deterministic embedding based on text
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(384)  # paraphrase-multilingual-MiniLM-L12-v2 has 384 dims
            embeddings.append(embedding)
        return np.array(embeddings)
    
    mock_model = MagicMock()
    mock_model.encode = mock_encode
    
    with patch('backend.services.vector_store.SentenceTransformer') as mock_st:
        mock_st.return_value = mock_model
        yield mock_st
