import json
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


DATA_PATH = Path(__file__).resolve().parent / "data" / "movies_2026.jsonl"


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


if __name__ == "__main__":
    documents = load_movie_documents()
    with DATA_PATH.open(encoding="utf-8") as movie_file:
        movie_count = sum(1 for line in movie_file if line.strip())
    print(f"영화 수: {movie_count}편, Document 수: {len(documents)}개")

    english_name_document = next(
        document
        for document in documents
        if any(
            not any("\uac00" <= character <= "\ud7a3" for character in name)
            and any(character.isascii() and character.isalpha() for character in name)
            for field in ("directors", "cast")
            for name in document.metadata[field]
        )
    )
    print("영어 표기가 포함된 영화 Document:")
    print(english_name_document.page_content)
    print(json.dumps(english_name_document.metadata, ensure_ascii=False, indent=2))
