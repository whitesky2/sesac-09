"""Streamlit chat UI for the movie RAG assistant.

Run from this folder: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st

from features import ABSTENTION, answer_movie_question_selected


NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


def make_reply(messages: list[dict]) -> dict:
    """Answer the latest user question and return serializable source card data."""
    question = messages[-1]["content"]
    answer, search_results = answer_movie_question_selected(question)
    is_abstention = answer == ABSTENTION
    sources = []
    if not is_abstention:
        for rank, (document, _score) in enumerate(search_results, start=1):
            metadata = document.metadata
            sources.append(
                {
                    "rank": rank,
                    "id": metadata["id"],
                    "title": metadata["title"],
                    "original_title": metadata["original_title"],
                    "release_date": metadata["release_date"],
                    "genres": list(metadata["genres"]),
                    "runtime": metadata["runtime"],
                    "vote_average": metadata["vote_average"],
                    "vote_count": metadata["vote_count"],
                    "directors": list(metadata["directors"]),
                    "cast": list(metadata["cast"]),
                    "page_content": document.page_content,
                }
            )
    return {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "is_abstention": is_abstention,
    }


def _render_assistant_message(message: dict) -> None:
    st.markdown(message["content"])
    if message.get("is_abstention", message["content"] == ABSTENTION):
        return

    for source in message.get("sources", []):
        st.markdown("---")
        st.markdown(f"**근거 [{source['rank']}] · {source['title']}**")
        if source["original_title"] != source["title"]:
            st.caption(f"원제: {source['original_title']}")
        runtime = (
            f"{source['runtime']}분"
            if source["runtime"] is not None
            else "정보 없음"
        )
        st.caption(
            f"개봉일: {source['release_date']} · "
            f"장르: {', '.join(source['genres']) or '정보 없음'} · "
            f"상영 시간: {runtime}"
        )
        st.caption(
            f"평점: {source['vote_average']} ({source['vote_count']}명 참여)"
        )
        if source["directors"]:
            st.caption(f"감독: {', '.join(source['directors'])}")
        if source["cast"]:
            st.caption(f"출연: {', '.join(source['cast'])}")
        with st.expander("근거 Document 글 보기"):
            st.markdown(source["page_content"])


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            _render_assistant_message(message)
        else:
            st.markdown(message["content"])


st.set_page_config(page_title="2026 영화 안내", page_icon=":material/chat:")
st.title("2026 개봉 영화 안내")
st.caption("영화 데이터 검색 결과를 근거로 답하고, 답변 아래에 근거 영화를 표시합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.chat_message("assistant"):
    st.markdown("2026년 개봉 영화에 관해 궁금한 것을 입력합니다.")

for saved_message in st.session_state.messages:
    _render_message(saved_message)

question = st.chat_input("예: 크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?")
if question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    _render_message(user_message)

    with st.chat_message("assistant"):
        with st.spinner("영화를 찾고 답을 만들고 있습니다"):
            reply = make_reply(st.session_state.messages)
        _render_assistant_message(reply)
    st.session_state.messages.append(reply)

st.caption(NOTICE)
