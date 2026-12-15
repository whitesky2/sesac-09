"""9일차 평가 도구: DeepEval 판사, RAGAS 지표 6개, 골든셋과 점수 읽고 쓰기.

RAGAS 의 지표 이름으로 개념을 배우고, 점수는 DeepEval 로 잽니다.
판사 모델은 solar-pro-4 입니다. solar-mini-4-5 는 검색된 문서에 없는 낱말(길버트증후군)을 있다고 보는 등
검색 지표를 너그럽게 판정했습니다(2026-12-14 시험). solar-pro-4 의 JSON 이 깨지는 판정만 solar-mini-4-5 로 다시 받습니다.
"""

import asyncio
import contextlib
import io
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # DeepEval 이 사용 통계를 밖으로 보내지 않게 합니다

import pandas as pd
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric, GEval)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain_upstage import ChatUpstage

from db_tools import load_env

HERE = Path(__file__).resolve().parent  # 이 파일이 있는 9일차 폴더. 상대 경로는 이 폴더 기준으로 읽고 씁니다

JUDGE_MODEL = "solar-pro-4"  # 판사 모델
FALLBACK_MODEL = "solar-mini-4-5"  # solar-pro-4 의 JSON 이 깨진 판정만 다시 받는 모델
REFUSAL = "제공된 문서에서 근거를 찾을 수 없어 답변할 수 없습니다."
METRIC_NAMES = ["Faithfulness", "Answer Relevancy", "Answer Correctness",
                "Context Precision", "Context Recall", "Context Relevancy"]  # RAGAS 이름, 앞 셋은 생성, 뒤 셋은 검색


WAITS = [5, 10, 20, 40]  # 요청 한도(429 오류)에 걸렸을 때 차례로 기다릴 초


def _is_rate_limit(error):
    """요청 한도 오류(429)인지 봅니다."""
    return "RateLimit" in type(error).__name__ or "429" in str(error)


class SolarJudge(DeepEvalBaseLLM):
    """DeepEval 판사로 쓰는 Solar. 지표가 JSON 형식(schema)을 주면 구조화 출력으로 받습니다.

    판정은 solar-pro-4 가 합니다. solar-pro-4 는 같은 꼴이 되풀이되는 긴 JSON 목록(예: {"verdict": "yes"} 여러 개)을
    쓰다 중간에 멈추는 일이 있어, 그때는 그 판정 하나만 solar-mini-4-5(fallback)로 다시 받습니다.
    여러 판정을 동시에 보내다 요청 한도(429)에 걸리면 WAITS 만큼 기다렸다 다시 보냅니다.
    """

    def __init__(self, model=JUDGE_MODEL, fallback=FALLBACK_MODEL, retries=3):
        load_env()  # .env 의 UPSTAGE_API_KEY 를 읽습니다
        self.model_name = model
        self.retries = retries
        self.llm = ChatUpstage(model=model, base_url="https://api.upstage.ai/v1", temperature=0)
        self.fallback = ChatUpstage(model=fallback, base_url="https://api.upstage.ai/v1", temperature=0) if fallback else None
        self.fallback_count = 0  # solar-mini-4-5 로 다시 받은 판정 수

    def load_model(self):
        return self.llm

    def _call(self, runnable, prompt):
        """runnable 에 prompt 를 보냅니다. 요청 한도에 걸리면 기다렸다 다시 보냅니다."""
        for wait in WAITS + [None]:
            try:
                return runnable.invoke(prompt)
            except Exception as error:
                if wait is None or not _is_rate_limit(error):
                    raise
                time.sleep(wait)

    async def _acall(self, runnable, prompt):
        """_call 의 비동기판입니다."""
        for wait in WAITS + [None]:
            try:
                return await runnable.ainvoke(prompt)
            except Exception as error:
                if wait is None or not _is_rate_limit(error):
                    raise
                await asyncio.sleep(wait)

    def _from_text(self, text, schema):
        start, end = text.find("{"), text.rfind("}")
        return schema.model_validate_json(text[start:end + 1])

    def _tries(self):
        """구조화 출력을 받을 모델과 횟수: 판사 모델 한 번, 형식이 깨지면 fallback 모델 retries 번."""
        tries = [self.llm]
        if self.fallback is not None:
            tries += [self.fallback] * self.retries
        return tries

    def generate(self, prompt, schema=None):
        if schema is None:
            return self._call(self.llm, prompt).content
        for number, llm in enumerate(self._tries()):
            self.fallback_count += number == 1
            out = self._call(llm.with_structured_output(schema, include_raw=True), prompt)
            if out["parsed"] is not None:
                return out["parsed"]
        return self._from_text(self._call(self.fallback or self.llm, prompt + "\n\nJSON 만 출력합니다.").content, schema)

    async def a_generate(self, prompt, schema=None):
        if schema is None:
            return (await self._acall(self.llm, prompt)).content
        for number, llm in enumerate(self._tries()):
            self.fallback_count += number == 1
            out = await self._acall(llm.with_structured_output(schema, include_raw=True), prompt)
            if out["parsed"] is not None:
                return out["parsed"]
        return self._from_text((await self._acall(self.fallback or self.llm, prompt + "\n\nJSON 만 출력합니다.")).content, schema)

    def get_model_name(self):
        return self.model_name


KOREAN_REASON_PROMPT = """아래는 RAG 평가 지표 하나의 계산 결과입니다.
점수가 왜 이 값인지 한국어 한두 문장으로 설명합니다. 점수 숫자는 그대로 씁니다. 영어 문장은 쓰지 않습니다.
감점된 항목이 있으면 무엇이 문제였는지 구체적으로 적습니다.
아래 값의 영어 이름(contradictions, supportive_reasons 같은 것)과 node 라는 말은 쓰지 않고, 괄호 안의 뜻으로 풀어 씁니다. 검색된 문서는 "1번 문서"처럼 순위 번호로 부릅니다.

{facts}

JSON 으로만 답합니다. 키 이름은 reason 입니다.
{{"reason": "..."}}"""

FACT_NAMES = {  # 지표가 넘기는 값의 뜻. 판사가 값을 잘못 읽지 않게 이름 옆에 붙입니다.
    "score": "점수",
    "input": "질문",
    "expected_output": "정답 답변",
    "contradictions": "감점된 주장의 이유 목록. (Ambiguous) 가 붙은 것은 검색된 문서로 확인되지 않는 주장이고, 그 뒤가 None 이면 판사가 이유를 따로 적지 않은 것",
    "irrelevant_statements": "질문과 관련 없다고 본 문장의 이유",
    "verdicts": "검색된 문서마다 정답 답변을 만드는 데 쓸모 있는지 본 판정(검색 순위 순서)",
    "supportive_reasons": "정답 답변의 문장 가운데 검색된 문서로 뒷받침되는 문장의 이유",
    "unsupportive_reasons": "정답 답변의 문장 가운데 검색된 문서로 뒷받침되지 않는 문장의 이유",
    "relevant_statements": "검색된 문서에서 질문과 관련 있다고 본 문장",
}


VERDICT_NOTE = ("\n\nIMPORTANT: Write every 'reason' value in Korean. Call the retrieval context nodes '1번 문서', '2번 문서' and so on. "
                "Keep JSON keys and verdict values ('yes', 'no', 'borderline') in English.")


def korean_template(base):
    """공식 문서의 템플릿 바꾸기(evaluation_template) 방식으로, 판정 이유(reason)를 한국어로 쓰게 합니다. 점수 계산은 그대로입니다."""

    class KoreanTemplate(base):
        @staticmethod
        def generate_verdicts(**kwargs):
            return base.generate_verdicts(**kwargs) + VERDICT_NOTE  # 판정마다 남기는 이유도 한국어로

        @staticmethod
        def generate_reason(**kwargs):
            facts = "\n".join(f"- {key}({FACT_NAMES.get(key, key)}): {value}" for key, value in kwargs.items()
                              if key not in ("multimodal", "strict", "content_type"))
            return KOREAN_REASON_PROMPT.format(facts=facts)

    return KoreanTemplate


def _template_of(metric_class):
    module = __import__(metric_class.__module__, fromlist=["x"])
    name = metric_class.__name__.replace("Metric", "Template")
    return getattr(module, name)


CORRECTNESS_STEPS = [
    "actual_output 의 사실이 expected_output 의 사실과 맞는지 비교한다.",
    "expected_output 의 핵심 사실(숫자, 이름, 방식)이 actual_output 에 빠졌으면 감점한다.",
    "expected_output 과 다른 사실이 있으면 크게 감점한다.",
    "expected_output 이 답변할 수 없다는 문장이면, actual_output 도 답변할 수 없다고 했을 때만 높은 점수를 준다.",
    "판정 이유(reason)는 한국어로 쓰고, actual_output 은 '답', expected_output 은 '정답 답변'이라고 부른다.",
]


def six_metrics(judge=None, threshold=0.5):
    """RAGAS 지표 6개를 DeepEval 지표로 만들어 RAGAS 이름을 키로 돌려줍니다."""
    judge = judge or SolarJudge()
    made = {}
    for name, metric_class in [("Faithfulness", FaithfulnessMetric), ("Answer Relevancy", AnswerRelevancyMetric),
                               ("Context Precision", ContextualPrecisionMetric), ("Context Recall", ContextualRecallMetric),
                               ("Context Relevancy", ContextualRelevancyMetric)]:
        extra = {"penalize_ambiguous_claims": True} if name == "Faithfulness" else {}  # RAGAS 처럼 문서로 확인되지 않는 주장도 감점합니다(기본값은 모순만 감점)
        made[name] = metric_class(model=judge, threshold=threshold,
                                  evaluation_template=korean_template(_template_of(metric_class)), **extra)
    made["Answer Correctness"] = GEval(name="Answer Correctness", model=judge, threshold=threshold,
                                       evaluation_steps=CORRECTNESS_STEPS,
                                       evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                                                          SingleTurnParams.EXPECTED_OUTPUT])
    return {name: made[name] for name in METRIC_NAMES}


def strip_citations(text):
    """답에 붙은 근거 번호 표시([근거 1], [근거 1, 쪽 71] 같은 것)를 뺍니다. 판사가 표시를 사실 주장으로 세지 않게 합니다."""
    return re.sub(r"\s*\[근거[^\]]*\]", "", text).strip()


def to_test_case(golden, answer, docs):
    """골든 하나와 RAG 의 답, 검색된 문서로 DeepEval 테스트 케이스를 만듭니다."""
    return LLMTestCase(input=golden["input"],
                       actual_output=strip_citations(answer),
                       expected_output=golden["expected_output"],
                       retrieval_context=[doc.page_content for doc in docs],
                       name=str(golden["id"]))


def _ragas_name(metric_name):
    """DeepEval 의 지표 이름(Contextual Recall, Answer Correctness [GEval], Answer Correctness [JevEval] 등)을 RAGAS 이름으로 바꿉니다."""
    return re.sub(r" \[(GEval|JevEval)\]$", "", metric_name).replace("Contextual", "Context")


def _quiet():
    """주피터에서는 화면 출력까지, 터미널에서는 표준 출력과 오류 출력을 잠시 모아 버립니다."""
    try:
        from IPython.utils.capture import capture_output
        return capture_output()
    except ImportError:
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        return stack


def run_metrics(cases, metrics, max_concurrent=3):
    """테스트 케이스를 지표로 평가하고 (문항, 지표, 점수, 통과, 이유) 표를 돌려줍니다."""
    with _quiet():  # evaluate 가 찍는 안내 글(주피터 화면 출력 포함)은 숨기고 표만 돌려줍니다
        result = evaluate(test_cases=cases, metrics=list(metrics.values()),
                          async_config=AsyncConfig(max_concurrent=max_concurrent),
                          display_config=DisplayConfig(print_results=False, show_indicator=False),
                          error_config=ErrorConfig(ignore_errors=True))  # 판정 한 건이 실패해도 나머지 결과는 받습니다
    rows = []
    for test in result.test_results:
        for data in test.metrics_data or []:
            rows.append({"문항": int(test.name), "지표": _ragas_name(data.name), "점수": data.score,
                         "통과": data.success, "이유": data.reason or data.error})
    table = pd.DataFrame(rows, columns=["문항", "지표", "점수", "통과", "이유"])
    table["점수"] = pd.to_numeric(table["점수"], errors="coerce")  # 판정이 실패한 칸(None)이 있어도 숫자 열로 둡니다(반올림, 평균이 되게)
    return table.sort_values(["문항", "지표"]).reset_index(drop=True)


def run_goldens(goldens, answers, docs_list, metrics, max_concurrent=3):
    """골든셋 전체를 평가합니다. 문서 안 문항은 받은 지표 모두, 문서 밖 문항은 Answer Correctness 만 잽니다.

    문서 밖 문항은 맞는 문서가 없으므로 검색 지표 3개가 뜻이 없고, Faithfulness 와 Answer Relevancy 는
    확인 불가로 답한 것이 옳았는지 가리지 못합니다(같은 확인 불가 답도 문항마다 점수가 갈림).
    그래서 정답 답변(확인 불가 문장)과 같은지만 봅니다.
    """
    inside, outside = [], []
    for golden, answer, docs in zip(goldens, answers, docs_list):
        case = to_test_case(golden, answer, docs)
        (inside if golden["in_doc"] else outside).append(case)
    tables = [run_metrics(inside, metrics, max_concurrent)]
    if outside and "Answer Correctness" in metrics:
        tables.append(run_metrics(outside, {"Answer Correctness": metrics["Answer Correctness"]}, max_concurrent))
    return pd.concat(tables).sort_values(["문항", "지표"]).reset_index(drop=True)


def score_table(scores):
    """문항별 점수 표를 지표마다 평균한 한 줄 표로 바꿉니다."""
    return scores.groupby("지표")["점수"].mean().reindex(METRIC_NAMES).round(2)


def load_golden(path="data/golden_drug.json"):
    """골든셋 JSON 을 읽어 골든(딕셔너리) 목록으로 돌려줍니다. 상대 경로는 9일차 폴더 기준입니다."""
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def save_golden(rows, path):
    """골든 목록을 JSON 으로 저장합니다. 한글이 그대로 보이게 씁니다."""
    path = HERE / path  # path 가 절대 경로면 그대로 씁니다
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def save_scores(label, scores, path="outputs/scores.json"):
    """문항별 점수 표를 label 이름으로 저장합니다. 파일에 있던 다른 label 의 결과는 그대로 둡니다."""
    path = HERE / path
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved[label] = {"평균": score_table(scores).to_dict(), "문항별": scores.to_dict(orient="records")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_scores(label, path="outputs/scores.json"):
    """save_scores 로 저장한 label 의 문항별 점수 표를 다시 읽습니다."""
    saved = json.loads((HERE / path).read_text(encoding="utf-8"))
    return pd.DataFrame(saved[label]["문항별"])
