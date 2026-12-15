import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


DATA_PATH = Path(__file__).resolve().parent / "data" / "movies_2026.jsonl"
CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "movies_2026"
EMBEDDING_MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"


def _display_list(values: list[str]) -> str:
    return ", ".join(values) if values else "정보 없음"


def movie_to_document(movie: dict[str, Any]) -> Document:
    release_date = movie["release_date"]
    release = date.fromisoformat(release_date)
    runtime = movie["runtime"]
    runtime_text = f"{runtime}분" if runtime is not None else "정보 없음"

    page_content = "\n".join(
        [
            f"제목: {movie['title']}",
            f"원제: {movie['original_title']}",
            f"개봉일: {release_date}",
            f"장르: {_display_list(movie['genres'])}",
            f"상영 시간: {runtime_text}",
            f"평점: {movie['vote_average']} ({movie['vote_count']}명 참여)",
            f"원어: {movie['original_language']}",
            f"감독: {_display_list(movie['directors'])}",
            f"감독 원어명: {_display_list(movie['directors_original'])}",
            f"출연: {_display_list(movie['cast'])}",
            f"출연 원어명: {_display_list(movie['cast_original'])}",
            f"줄거리: {movie['overview']}",
        ]
    )

    metadata = {
        "id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "release_date": release_date,
        "release_year": release.year,
        "release_month": release.month,
        "genres": movie["genres"],
        "original_language": movie["original_language"],
        "runtime": runtime,
        "vote_average": movie["vote_average"],
        "vote_count": movie["vote_count"],
        "directors": movie["directors"],
        "directors_original": movie["directors_original"],
        "cast": movie["cast"],
        "cast_original": movie["cast_original"],
        "poster_path": movie["poster_path"],
    }
    return Document(page_content=page_content, metadata=metadata)


def load_movie_documents() -> list[Document]:
    documents = []
    with DATA_PATH.open(encoding="utf-8") as movie_file:
        for line in movie_file:
            if line.strip():
                documents.append(movie_to_document(json.loads(line)))
    return documents


@lru_cache(maxsize=1)
def get_movie_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )


def index_movie_documents() -> int:
    documents = load_movie_documents()
    ids = [str(document.metadata["id"]) for document in documents]
    get_movie_vector_store().add_documents(documents=documents, ids=ids)
    return len(documents)


def search_movies(question: str, k: int = 3) -> list[tuple[Document, float]]:
    return get_movie_vector_store().similarity_search_with_score(question, k=k)


if __name__ == "__main__":
    document_count = index_movie_documents()
    index_movie_documents()
    stored_movie_count = len(get_movie_vector_store().get()["ids"])
    print(f"Document 수: {document_count}개, Chroma 영화 수(두 번 적재 후): {stored_movie_count}개")

    question = "닥터 둠의 위협에 맞서 히어로들이 다시 뭉치는 영화는?"
    print(f"질문: {question}")
    for rank, (document, distance) in enumerate(search_movies(question, k=3), start=1):
        print(f"{rank}. {document.metadata['title']} (distance: {distance:.4f}, 낮을수록 가까움)")
