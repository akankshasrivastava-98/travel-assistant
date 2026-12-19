"""Store chunks and their vectors in Qdrant, and search them."""
from qdrant_client import QdrantClient, models

from travel_assistant.config import settings

# fields we filter on later get an index, so filtering stays fast
INDEXED_FIELDS = {
    "operator": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "language": models.PayloadSchemaType.KEYWORD,
    "doc_file": models.PayloadSchemaType.KEYWORD,
    "is_current": models.PayloadSchemaType.BOOL,
}


def get_client():
    """http://... -> the Qdrant server in Docker; anything else -> a local
    folder (handy for tests, no server needed)."""
    url = settings.qdrant_url
    if url.startswith("http"):
        return QdrantClient(url=url)
    return QdrantClient(path=url)


def collection_name(embedder_short_name):
    return f"policies__{embedder_short_name}"


def ensure_collection(client, name, dim, recreate=False):
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        for field, schema in INDEXED_FIELDS.items():
            client.create_payload_index(name, field_name=field, field_schema=schema)


def upsert_chunks(client, name, chunks, vectors, batch_size=64):
    """Insert or update. Same chunk id -> the point is overwritten, so
    running the build twice gives the same collection."""
    points = [
        models.PointStruct(id=c.id, vector=v, payload={**c.metadata, "text": c.text})
        for c, v in zip(chunks, vectors)
    ]
    for i in range(0, len(points), batch_size):
        client.upsert(name, points=points[i:i + batch_size])


def delete_stale(client, name, keep_ids):
    """Remove points whose chunk no longer exists (a document got shorter
    or was deleted), so the index always matches the documents."""
    keep, stale, offset = set(keep_ids), [], None
    while True:
        points, offset = client.scroll(name, limit=256, offset=offset,
                                       with_payload=False, with_vectors=False)
        stale += [p.id for p in points if str(p.id) not in keep]
        if offset is None:
            break
    if stale:
        client.delete(name, points_selector=models.PointIdsList(points=stale))
    return len(stale)


def search(client, name, query_vector, limit=5, operator=None, current_only=True):
    conditions = []
    if current_only:
        conditions.append(models.FieldCondition(
            key="is_current", match=models.MatchValue(value=True)))
    if operator:
        conditions.append(models.FieldCondition(
            key="operator", match=models.MatchValue(value=operator)))
    result = client.query_points(
        name, query=query_vector, limit=limit, with_payload=True,
        query_filter=models.Filter(must=conditions) if conditions else None,
    )
    return result.points