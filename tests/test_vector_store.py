# tests/test_vector_store.py
import chromadb
import pytest


@pytest.fixture
def in_memory_collection():
    """每个测试使用独立的内存 ChromaDB collection，测试结束后销毁。"""
    import uuid
    client = chromadb.EphemeralClient()
    collection_name = f"test_violations_{uuid.uuid4().hex[:8]}"
    collection = client.create_collection(
        collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def test_add_case_returns_id(in_memory_collection):
    from backend.services.vector_store import add_case
    case_id = add_case(
        text="加我威信领红包",
        content_type="comment",
        category="诈骗引流",
        collection=in_memory_collection,
    )
    assert isinstance(case_id, str)
    assert len(case_id) > 0


def test_search_similar_returns_list(in_memory_collection):
    from backend.services.vector_store import add_case, search_similar
    add_case("加我威信领红包", "comment", "诈骗引流", collection=in_memory_collection)
    add_case("点击链接领奖品", "comment", "诈骗引流", collection=in_memory_collection)

    results = search_similar("私信我领红包", n_results=2, collection=in_memory_collection)
    assert isinstance(results, list)
    assert len(results) <= 2
    assert "text" in results[0]
    assert "category" in results[0]
    assert "similarity" in results[0]
    assert 0.0 <= results[0]["similarity"] <= 1.0


def test_search_similar_empty_collection_returns_empty(in_memory_collection):
    from backend.services.vector_store import search_similar
    results = search_similar("任意文本", collection=in_memory_collection)
    assert results == []


def test_get_count(in_memory_collection):
    from backend.services.vector_store import add_case, get_count
    add_case("测试文本", "comment", "诈骗引流", collection=in_memory_collection)
    assert get_count(collection=in_memory_collection) == 1
