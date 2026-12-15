"""9일차 빠른 확인 도구: Jev 로 RAGAS 6지표를 잽니다. 판사 LLM 을 부르지 않습니다.

노트북 02 의 심층 평가(eval_tools.six_metrics, 판사 모델 solar-pro-4)와 같은 지표 6개, 같은 표 꼴입니다.
- Faithfulness, Answer Relevancy, Context Precision, Context Recall, Context Relevancy:
  DeepEval 지표를 eval_mode="system_one" 으로 만들면 Jev 가 지표마다 정해 둔 질문 3개(참거짓 판정 문장 2개,
  4단계 정도 질문 1개)에 답하고, 판정 문장의 참일 확률과 정도 질문의 단계를 2:1:1 로 가중 평균한 값이 점수입니다.
  판사 모델처럼 주장이나 문장을 하나씩 세지는 않습니다.
- Answer Correctness: G-Eval 에는 Jev 로 재는 방식이 없어, JevEval 지표에 판정 문장 하나를 주어 잽니다(점수 = 참일 확률).
- Jev 요청 한도로 판정이 실패해 점수가 빈 문항은 잠시 쉬었다가 그 문항만 다시 잽니다.
- 문서 밖 문항은 eval_tools.run_goldens 처럼 Answer Correctness 만 잽니다.
Jev 는 Timely Router 키(TIMELY_API_KEY)로 부릅니다(typesafe-sdk 패키지가 필요합니다).
"""

import os
import time

import pandas as pd
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric, JevEval)
from deepeval.metrics.jev_eval import Noul
from deepeval.models import TypeSafeModel
from deepeval.test_case import SingleTurnParams

from db_tools import load_env
from eval_tools import METRIC_NAMES, run_goldens

ANSWER_NOUL = "actual_output 은 expected_output 과 같은 사실을 말한다."  # Answer Correctness 를 묻는 판정 문장


def make_jev():
    """.env 의 TIMELY_API_KEY 로 Jev 를 부르는 DeepEval 모델(TypeSafeModel)을 만듭니다."""
    load_env()  # 9일차 폴더와 그 위 폴더의 .env 를 읽습니다
    return TypeSafeModel(model="jev",  # Timely Router 의 Jev 모델 이름
                         api_key=os.getenv("TIMELY_API_KEY"),  # DeepEval 기본값(TYPESAFE_API_KEY) 대신 Timely Router 키
                         base_url="https://api.timelyrouter.ai")  # Timely Router 주소


def jev_metrics(jev=None, threshold=0.5):
    """RAGAS 6지표를 Jev 로 재는 DeepEval 지표 6개를 RAGAS 이름을 키로 돌려줍니다(eval_tools.six_metrics 와 같은 꼴)."""
    jev = jev or make_jev()
    made = {}
    for name, metric_class in [("Faithfulness", FaithfulnessMetric), ("Answer Relevancy", AnswerRelevancyMetric),
                               ("Context Precision", ContextualPrecisionMetric), ("Context Recall", ContextualRecallMetric),
                               ("Context Relevancy", ContextualRelevancyMetric)]:
        made[name] = metric_class(eval_mode="system_one",  # LLM 을 부르지 않고 Jev 가 지표 전체를 정합니다
                                  system_one_model=jev, threshold=threshold)
    made["Answer Correctness"] = JevEval(name="Answer Correctness", questions=[Noul(ANSWER_NOUL)], system_one_model=jev,
                                         threshold=threshold,
                                         evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT])
    return {name: made[name] for name in METRIC_NAMES}


def jev_check(goldens, answers, docs_list, jev=None, tries=3, wait=30):
    """골든셋 전체를 Jev 6지표로 재서 eval_tools.run_goldens 와 같은 (문항, 지표, 점수, 통과, 이유) 표로 돌려줍니다.

    Jev 요청 한도로 판정이 실패하면 점수가 비므로, 빈 점수가 있는 문항만 wait 초 쉬었다가 다시 잽니다(모두 tries 번까지).
    """
    metrics = jev_metrics(jev)
    table = run_goldens(goldens, answers, docs_list, metrics, max_concurrent=5)  # Jev 는 빨라서 동시에 5건까지
    for _ in range(tries - 1):
        failed = set(table.loc[table["점수"].isna(), "문항"])  # 판정이 실패해 점수가 빈 문항 번호
        if not failed:
            break
        time.sleep(wait)  # 요청 한도가 풀리기를 기다립니다
        picked = [(golden, answer, docs) for golden, answer, docs in zip(goldens, answers, docs_list) if golden["id"] in failed]
        again = run_goldens([p[0] for p in picked], [p[1] for p in picked], [p[2] for p in picked], metrics, max_concurrent=5)
        table = pd.concat([table[~table["문항"].isin(failed)], again]).sort_values(["문항", "지표"]).reset_index(drop=True)
    table["점수"] = pd.to_numeric(table["점수"], errors="coerce")  # 다시 잰 표를 이어 붙여도 숫자 열로 둡니다
    return table
