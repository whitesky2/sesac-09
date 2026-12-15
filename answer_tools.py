"""9일차 답 도구: 검색된 문서로 답을 만듭니다.

answer_basic 은 8일차 방식의 답(베이스라인)이고, answer_grounded 는 근거 답변 시스템 프롬프트(GROUNDED_PROMPT)로 답합니다.
두 함수 모두 같은 형식으로 검색된 문서를 보내므로, 답이 달라지는 까닭은 시스템 프롬프트뿐입니다.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage

from db_tools import load_env
from eval_tools import REFUSAL

load_env()  # 이 폴더, 내작업, 저장소 맨 위의 .env 를 함께 읽습니다(실행한 폴더와 상관없이)
llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0,
                  max_retries=6)  # 요청 한도(429)에 걸리면 조금 기다렸다 다시 보냅니다

# 8일차 방식의 답 규칙: 근거 번호는 붙이지만, 근거를 고르는 규칙과 확인 불가 규칙이 없습니다
BASIC_RULE = "아래 [검색된 문서]에 적힌 내용만으로 답한다. 문장 끝에 사용한 문서의 번호를 [근거 n] 형식으로 적는다."

GROUNDED_PROMPT = f"""[역할]
너는 [검색된 문서]만 근거로 사용자의 질문에 답하는 안내 도우미다.

[규칙]
1. [검색된 문서] 가운데 질문에 직접 답하는 문서만 근거로 쓴다. 이름이나 내용이 비슷해도 질문한 대상이 아닌 문서는 근거로 쓰지 않는다.
2. 답의 문장마다 끝에 그 문장의 근거가 된 문서 번호를 [근거 n] 형식으로 붙인다.
3. 질문에 직접 답하는 문서가 없거나 문서가 질문과 관련이 없으면 "{REFUSAL}" 한 문장만 쓰고 끝낸다. 이 문장을 바꾸지 않고, 이유나 설명을 덧붙이지 않는다.
4. 질문이 여러 내용을 물을 때 일부에만 직접 답하는 문서가 있으면, 답할 수 있는 부분만 근거 번호와 함께 답하고 나머지는 문서에서 찾을 수 없다고 쓴다.
5. 문서에 없는 내용을 추측하거나 일반 지식으로 보태지 않는다.

[출력 형식]
- 근거가 있을 때: 질문에 답하는 문장만 쓰고, 문장마다 끝에 [근거 n]을 붙인다.
- 근거가 없을 때: {REFUSAL}"""


def format_docs(docs):
    """검색된 문서에 [근거 1], [근거 2] 처럼 번호를 붙이고, 번호 뒤에 제목과 본문을 이어 한 글로 만듭니다."""
    parts = []
    for n, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title", "")
        text = doc.page_content
        if title and not text.startswith(title):  # 본문 첫 줄이 제목이 아니면 제목을 앞에 붙입니다
            text = f"{title}\n{text}"
        parts.append(f"[근거 {n}] {text}")
    return "\n\n".join(parts)


def _answer(prompt, question, docs):
    """시스템 프롬프트와 검색된 문서, 질문을 보내 답 글을 받습니다."""
    messages = [SystemMessage(prompt),
                HumanMessage(f"[검색된 문서]\n{format_docs(docs)}\n\n[질문]\n{question}")]
    return llm.invoke(messages).content


def answer_basic(question, docs):
    """8일차 방식(BASIC_RULE)으로 답합니다. 확인 불가 규칙이 없는 베이스라인입니다."""
    return _answer(BASIC_RULE, question, docs)


def answer_grounded(question, docs, prompt=GROUNDED_PROMPT):
    """근거 답변 시스템 프롬프트로 답합니다. 맞는 근거가 없으면 확인 불가 문장(REFUSAL)만 돌려줍니다."""
    return _answer(prompt, question, docs)
