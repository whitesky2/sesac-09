"""9일차 의약품 안내문 저장소: 안내문 394건을 읽고 Supabase 에 적재합니다.

식품의약품안전처 의약품개요정보(e약은요) 안내문 394건(data/drugs/docs.jsonl)을 Document 로 바꿔
Supabase 의 drug_docs 테이블에 넣습니다. 8일차 chunks 테이블과는 따로 둡니다. 노트북에서 가져와 사용합니다.
출처: 공공데이터포털(이용허락범위 제한 없음). 수업 예시이며 실제 복용은 안내문과 약사의 설명을 따릅니다.
"""

import json
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_postgres import Column, PGVectorStore
from langchain_upstage import UpstageEmbeddings

from db_tools import _ask_database, connect_db, load_env

DRUG_TABLE = "drug_docs"
HERE = Path(__file__).resolve().parent  # 이 파일이 있는 9일차 폴더. 실행 위치와 상관없이 같은 파일을 읽습니다
DOCS_PATH = HERE / "data" / "drugs" / "docs.jsonl"
METADATA_COLUMNS = ["doc_id", "title", "manufacturer", "form", "efficacy_group"]  # 테이블의 열로 두는 메타데이터

_store = None  # 처음 get_store 를 호출할 때 만듭니다
_memory = None


def load_docs(path=DOCS_PATH):
    """안내문을 Document 목록으로 읽습니다. 글은 제목, 줄바꿈, 본문(제조사, 효능, 용법, 주의 등의 줄) 순서입니다. 상대 경로는 9일차 폴더 기준입니다."""
    path = HERE / path  # path 가 절대 경로면 그대로 씁니다
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        metadata = {"doc_id": row["doc_id"], "title": row["title"], **row["metadata"]}
        docs.append(Document(page_content=row["title"] + "\n" + row["text"], metadata=metadata))
    return docs


def make_embeddings():
    """.env 의 Upstage 키로 solar-embedding-2 임베딩 모델을 만듭니다."""
    load_env()
    return UpstageEmbeddings(model="solar-embedding-2", base_url="https://api.upstage.ai/v1")


def doc_ids(docs):
    """안내문마다 doc_id 에서 정한 uuid 를 만듭니다. 다시 적재해도 같은 행을 덮어써 겹치지 않습니다."""
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, doc.metadata["doc_id"])) for doc in docs]


def count_rows():
    """drug_docs 테이블의 행 수를 셉니다. 테이블이 없으면 None 입니다."""
    if _ask_database("SELECT to_regclass($1)", "public." + DRUG_TABLE) is None:
        return None
    return _ask_database(f"SELECT count(*) FROM {DRUG_TABLE}")


def get_store():
    """drug_docs 테이블의 검색 저장소를 돌려줍니다. 테이블이 없거나 덜 찼으면 만들고 394건을 적재합니다(처음 한 번, 1~2분)."""
    global _store
    if _store is not None:
        return _store
    docs = load_docs()
    rows = count_rows()
    engine = connect_db()
    if rows is None:
        engine.init_vectorstore_table(table_name=DRUG_TABLE,
                                      vector_size=1024,  # solar-embedding-2 벡터 길이
                                      metadata_columns=[Column(name, "TEXT") for name in METADATA_COLUMNS])
    store = PGVectorStore.create_sync(engine=engine, embedding_service=make_embeddings(),
                                      table_name=DRUG_TABLE, metadata_columns=METADATA_COLUMNS)
    if rows != len(docs):
        store.add_documents(docs, ids=doc_ids(docs))  # 같은 id 는 덮어쓰므로 중간에 실패해도 다시 실행하면 이어서 채웁니다
        print(f"{DRUG_TABLE} 테이블에 안내문 {len(docs)}건을 적재했습니다.")
    _store = store  # 적재가 끝난 뒤에만 저장해 둡니다(중간에 실패하면 다음 호출에서 다시 적재)
    return _store


def memory_store(docs=None):
    """DB 없이 쓰는 메모리 검색 저장소를 돌려줍니다. 같은 안내문과 solar-embedding-2 로 만들고, 노트북이 실행되는 동안만 둡니다."""
    global _memory
    if docs is not None:
        store = InMemoryVectorStore(embedding=make_embeddings())
        store.add_documents(docs)
        return store
    if _memory is None:
        store = InMemoryVectorStore(embedding=make_embeddings())
        store.add_documents(load_docs())  # 요청 한도(429) 등으로 실패하면 여기서 멈춥니다
        _memory = store  # 다 넣은 뒤에만 저장해 둡니다(실패한 빈 저장소를 다시 돌려주지 않음)
    return _memory
