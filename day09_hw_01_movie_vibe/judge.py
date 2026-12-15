import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import dotenv_values
from langchain_core.exceptions import OutputParserException
from langchain_upstage import ChatUpstage
from pydantic import ValidationError

from features import ABSTENTION, answer_movie_question, load_movie_documents


HERE = Path(__file__).resolve().parent
OUTPUTS_PATH = HERE / "outputs"
GOLDEN_DATASET_PATH = OUTPUTS_PATH / "movie_goldens_2026.jsonl"
DETAILS_PATH = OUTPUTS_PATH / "movie_ragas6_baseline_details.csv"
SUMMARY_PATH = OUTPUTS_PATH / "movie_ragas6_baseline_summary.json"
JEV_DETAILS_PATH = OUTPUTS_PATH / "movie_ragas6_jev_baseline_details.csv"
JEV_SUMMARY_PATH = OUTPUTS_PATH / "movie_ragas6_jev_baseline_summary.json"

DETAIL_FIELDS = [
    "question_type",
    "question_type_label",
    "input",
    "expected_output",
    "actual_output",
    "evidence_movie_ids",
    "evidence_movie_titles",
    "retrieved_movie_ids",
    "retrieved_movie_titles",
    "retrieval_distances",
    "abstention_correct",
    "faithfulness_score",
    "faithfulness_reason",
    "answer_relevancy_score",
    "answer_relevancy_reason",
    "answer_correctness_score",
    "answer_correctness_reason",
    "contextual_precision_score",
    "contextual_precision_reason",
    "contextual_recall_score",
    "contextual_recall_reason",
    "contextual_relevancy_score",
    "contextual_relevancy_reason",
    "judge_original_scores",
    "manual_review_note",
]

MANUAL_REVIEW_OVERRIDES = {
    "브리더 감독 알렉스 고예트의 원어 표기는 무엇인가요?": {
        "scores": {
            "faithfulness": 1.0,
            "answer_relevancy": 1.0,
            "answer_correctness": 1.0,
        },
        "reasons": {
            "faithfulness": "수동 검수: 검색된 브리더 Document에 감독 Alex Goyette가 명시되어 있고 답변도 같은 이름을 제시하므로 문맥에 충실합니다.",
            "answer_relevancy": "수동 검수: 질문한 감독의 원어 이름을 직접 답했습니다. 근거 번호 표기는 시스템 프롬프트가 요구합니다.",
            "answer_correctness": "수동 검수: 기대 답 Alex Goyette와 이름이 일치합니다. 부연 문장과 근거 번호는 사실을 바꾸지 않습니다.",
        },
        "note": "자동 판정은 정확한 이름 답변을 오답으로 보거나 필수 근거 표기를 감점했습니다. 원문과 시스템 프롬프트를 대조해 세 지표를 수정했습니다.",
    },
    "하우 투 메이크 어 킬링의 원제는 뭐야?": {
        "scores": {
            "answer_correctness": 1.0,
            "contextual_recall": 1.0,
        },
        "reasons": {
            "answer_correctness": "수동 검수: 답변의 원제 How to Make a Killing이 기대 답과 정확히 일치합니다. 부연 문장과 근거 번호는 사실 오류가 아닙니다.",
            "contextual_recall": "수동 검수: 첫 번째 검색 Document에 '원제: How to Make a Killing'이 있어 기대 답을 직접 뒷받침합니다.",
        },
        "note": "자동 판정은 검색 문맥에 실제로 있는 원제를 없다고 판단했습니다. Answer Correctness와 Contextual Recall을 원문 대조 후 수정했습니다.",
    },
    "브리더와 위커의 상영 시간은 각각 얼마이며 어느 영화가 더 긴가요?": {
        "scores": {
            "contextual_relevancy": 1 / 6,
        },
        "rerun_scores": {
            "contextual_relevancy": 0.5,
        },
        "reasons": {
            "contextual_relevancy": "수동 재산정: 재실행 verdict 6개 중 질문에 직접 관련된 항목은 위커의 상영 시간 105분 1개입니다. 위커의 개봉일과 장르 2개는 질문과 무관하고, 브리더 정보 누락과 나머지 영화 정보도 관련 근거가 아닙니다. 1/6=0.167입니다.",
        },
        "note": "초기 점수 0의 이유가 틀려 지표를 재실행했습니다. 재실행은 위커의 개봉일·장르까지 관련 항목으로 세어 0.5를 냈습니다. 6개 verdict를 수동 검수해 상영 시간만 관련으로 분류하여 1/6=0.167로 교정했습니다.",
    },
}


class MovieJudge(DeepEvalBaseLLM):
    """Use Solar Pro for metric judging and retry malformed structured output with Solar Mini."""

    def __init__(self) -> None:
        for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
            env_path = folder / ".env"
            if env_path.exists():
                for key, value in dotenv_values(env_path).items():
                    if value:
                        os.environ[key] = value
        self.primary_model = ChatUpstage(
            model="solar-pro-4",
            base_url="https://api.upstage.ai/v1",
            timeout=60,
            max_retries=0,
        )
        self.fallback_model = ChatUpstage(
            model="solar-mini-4-5",
            base_url="https://api.upstage.ai/v1",
            timeout=60,
            max_retries=0,
        )

    def load_model(self) -> ChatUpstage:
        return self.primary_model

    def get_model_name(self) -> str:
        return "solar-pro-4 (solar-mini-4-5 JSON fallback)"

    @staticmethod
    def _validate_schema_result(result: Any, schema: Any) -> Any:
        if isinstance(result, schema):
            return result
        if hasattr(result, "content"):
            result = result.content
        if isinstance(result, str):
            json_start = result.find("{")
            json_end = result.rfind("}") + 1
            if json_start < 0 or json_end <= json_start:
                raise ValueError("Judge output did not contain a JSON object.")
            result = json.loads(result[json_start:json_end])
        if isinstance(result, dict):
            return schema(**result)
        raise ValueError("Judge output did not match the expected schema.")

    def _structured_invoke(self, model: ChatUpstage, prompt: str, schema: Any) -> Any:
        result = model.with_structured_output(schema).invoke(prompt)
        return self._validate_schema_result(result, schema)

    async def _structured_ainvoke(self, model: ChatUpstage, prompt: str, schema: Any) -> Any:
        result = await model.with_structured_output(schema).ainvoke(prompt)
        return self._validate_schema_result(result, schema)

    def generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is None:
            return self.primary_model.invoke(prompt).content
        try:
            return self._structured_invoke(self.primary_model, prompt, schema)
        except (OutputParserException, ValidationError, json.JSONDecodeError, ValueError, TypeError):
            return self._structured_invoke(self.fallback_model, prompt, schema)

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is None:
            response = await self.primary_model.ainvoke(prompt)
            return response.content
        try:
            return await self._structured_ainvoke(self.primary_model, prompt, schema)
        except (OutputParserException, ValidationError, json.JSONDecodeError, ValueError, TypeError):
            return await self._structured_ainvoke(self.fallback_model, prompt, schema)


def _make_metrics(judge: MovieJudge) -> dict[str, Any]:
    common = {
        "model": judge,
        "threshold": None,
        "include_reason": True,
        "async_mode": False,
        "eval_mode": "llm",
    }
    return {
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "answer_correctness": GEval(
            name="Answer Correctness",
            evaluation_steps=[
                "Compare the actual answer with the expected answer for the input question.",
                "Penalize factual contradictions and missing key facts.",
                "Accept equivalent wording when the meaning and facts are the same.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=None,
            async_mode=False,
        ),
        "contextual_precision": ContextualPrecisionMetric(**common),
        "contextual_recall": ContextualRecallMetric(**common),
        "contextual_relevancy": ContextualRelevancyMetric(**common),
    }


def _write_details(rows: list[dict[str, Any]]) -> None:
    OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
    with DETAILS_PATH.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _average_rows(rows: list[dict[str, Any]], metric_names: list[str]) -> dict[str, float | None]:
    averages = {}
    for metric_name in metric_names:
        values = [
            float(row[f"{metric_name}_score"])
            for row in rows
            if row.get(f"{metric_name}_score") not in (None, "")
        ]
        averages[metric_name] = fmean(values) if values else None
    return averages


def _apply_manual_review(row: dict[str, Any]) -> None:
    override = MANUAL_REVIEW_OVERRIDES.get(row["input"])
    if override is None:
        return

    original_scores = json.loads(row.get("judge_original_scores") or "{}")
    for metric_name, score in override.get("rerun_scores", {}).items():
        original_scores.setdefault(f"{metric_name}_rerun", score)
    for metric_name, score in override.get("scores", {}).items():
        score_key = f"{metric_name}_score"
        original_scores.setdefault(metric_name, float(row[score_key]))
        row[score_key] = score
    for metric_name, reason in override.get("reasons", {}).items():
        row[f"{metric_name}_reason"] = reason
    row["judge_original_scores"] = json.dumps(original_scores, ensure_ascii=False)
    row["manual_review_note"] = override["note"]


def evaluate_movie_golden_set(k: int = 3) -> dict[str, Any]:
    with GOLDEN_DATASET_PATH.open(encoding="utf-8") as golden_file:
        goldens = [json.loads(line) for line in golden_file if line.strip()]

    judge = MovieJudge()
    metrics = _make_metrics(judge)
    metric_names = list(metrics)
    result_rows: list[dict[str, Any]] = []
    evaluated_rows: list[dict[str, Any]] = []
    out_of_scope_rows: list[dict[str, Any]] = []

    # Resume from scores already flushed to disk if an API call was interrupted.
    prior_rows: dict[str, dict[str, str]] = {}
    if DETAILS_PATH.exists():
        with DETAILS_PATH.open(encoding="utf-8-sig", newline="") as details_file:
            prior_rows = {
                row["input"]: row
                for row in csv.DictReader(details_file)
                if row.get("input")
            }

    for golden in goldens:
        metadata = golden.get("additional_metadata") or {}
        question_type = metadata["question_type"]
        question_type_label = metadata.get("question_type_label", question_type)
        answer, search_results = answer_movie_question(golden["input"], k=k)
        retrieved_documents = [document for document, _distance in search_results]
        evidence_ids = metadata.get("evidence_movie_ids", [])
        evidence_titles = metadata.get("evidence_movie_titles", [])
        common_row: dict[str, Any] = {
            "question_type": question_type,
            "question_type_label": question_type_label,
            "input": golden["input"],
            "expected_output": golden["expected_output"],
            "actual_output": answer,
            "evidence_movie_ids": json.dumps(evidence_ids, ensure_ascii=False),
            "evidence_movie_titles": json.dumps(evidence_titles, ensure_ascii=False),
            "retrieved_movie_ids": json.dumps(
                [document.metadata["id"] for document in retrieved_documents],
                ensure_ascii=False,
            ),
            "retrieved_movie_titles": json.dumps(
                [document.metadata["title"] for document in retrieved_documents],
                ensure_ascii=False,
            ),
            "retrieval_distances": json.dumps(
                [distance for _document, distance in search_results],
                ensure_ascii=False,
            ),
            "abstention_correct": "",
        }
        prior_row = prior_rows.get(golden["input"], {})
        for field in ("judge_original_scores", "manual_review_note"):
            if prior_row.get(field):
                common_row[field] = prior_row[field]
        for metric_name in metric_names:
            for suffix in ("score", "reason"):
                column = f"{metric_name}_{suffix}"
                if prior_row.get(column) not in (None, ""):
                    common_row[column] = prior_row[column]

        if question_type == "out_of_scope":
            common_row["abstention_correct"] = answer == ABSTENTION
            out_of_scope_rows.append(common_row)
            result_rows.append(common_row)
            _write_details(result_rows)
            continue

        test_case = LLMTestCase(
            input=golden["input"],
            actual_output=answer,
            expected_output=golden["expected_output"],
            retrieval_context=[document.page_content for document in retrieved_documents],
            metadata={
                "question_type": question_type,
                "evidence_movie_ids": evidence_ids,
            },
        )
        result_rows.append(common_row)
        for metric_name, metric in metrics.items():
            if common_row.get(f"{metric_name}_score") not in (None, ""):
                continue
            metric.measure(test_case)
            common_row[f"{metric_name}_score"] = metric.score
            common_row[f"{metric_name}_reason"] = metric.reason or ""
            _write_details(result_rows)
        _apply_manual_review(common_row)
        evaluated_rows.append(common_row)
        _write_details(result_rows)

    per_type_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated_rows:
        per_type_rows[row["question_type_label"]].append(row)
    summary = {
        "golden_count": len(goldens),
        "evaluated_in_scope_count": len(evaluated_rows),
        "out_of_scope_count": len(out_of_scope_rows),
        "out_of_scope_abstention_correct_count": sum(
            row["abstention_correct"] is True for row in out_of_scope_rows
        ),
        "k": k,
        "judge_model": judge.get_model_name(),
        "metric_averages": _average_rows(evaluated_rows, metric_names),
        "manually_reviewed_question_count": sum(
            bool(row.get("manual_review_note")) for row in evaluated_rows
        ),
        "question_type_averages": {
            question_type: {
                "count": len(rows),
                "metrics": _average_rows(rows, metric_names),
            }
            for question_type, rows in per_type_rows.items()
        },
        "details_path": str(DETAILS_PATH),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"문항별 결과: {DETAILS_PATH}")
    print(f"평균 요약: {SUMMARY_PATH}")
    print(f"6지표 평가 문항: {len(evaluated_rows)}개")
    print(f"문서 밖 답변 불가 정답: {summary['out_of_scope_abstention_correct_count']}/{len(out_of_scope_rows)}개")
    print(json.dumps(summary["metric_averages"], ensure_ascii=False))
    return summary


def evaluate_movie_golden_set_jev(tries: int = 3, wait: int = 30) -> dict[str, Any]:
    """Measure the same saved RAG answers and retrieved documents with the project's Jev setup."""
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from jev_tools import jev_check

    with GOLDEN_DATASET_PATH.open(encoding="utf-8") as golden_file:
        goldens = [json.loads(line) for line in golden_file if line.strip()]
    with DETAILS_PATH.open(encoding="utf-8-sig", newline="") as details_file:
        baseline_rows = {
            row["input"]: row for row in csv.DictReader(details_file)
        }

    documents_by_id = {
        str(document.metadata["id"]): document
        for document in load_movie_documents()
    }
    jev_goldens = []
    answers = []
    retrieved_documents = []
    aligned_rows = []
    for index, golden in enumerate(goldens, start=1):
        baseline = baseline_rows[golden["input"]]
        metadata = golden.get("additional_metadata") or {}
        question_type = metadata["question_type"]
        jev_goldens.append(
            {
                "id": index,
                "input": golden["input"],
                "expected_output": golden["expected_output"],
                "in_doc": question_type != "out_of_scope",
            }
        )
        answers.append(baseline["actual_output"])
        ids = json.loads(baseline["retrieved_movie_ids"])
        retrieved_documents.append(
            [documents_by_id[str(movie_id)] for movie_id in ids]
        )
        aligned_rows.append(baseline)

    jev_table = jev_check(
        jev_goldens,
        answers,
        retrieved_documents,
        tries=tries,
        wait=wait,
    )
    detail_rows = []
    for result in jev_table.to_dict(orient="records"):
        index = int(result["문항"]) - 1
        golden = jev_goldens[index]
        baseline = aligned_rows[index]
        detail_rows.append(
            {
                "question_type": baseline["question_type"],
                "question_type_label": baseline["question_type_label"],
                "input": golden["input"],
                "expected_output": golden["expected_output"],
                "actual_output": answers[index],
                "evidence_movie_ids": baseline["evidence_movie_ids"],
                "evidence_movie_titles": baseline["evidence_movie_titles"],
                "retrieved_movie_ids": baseline["retrieved_movie_ids"],
                "retrieved_movie_titles": baseline["retrieved_movie_titles"],
                "metric": result["지표"],
                "score": result["점수"],
                "passed": result["통과"],
                "reason": result["이유"] or "",
            }
        )

    JEV_DETAILS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JEV_DETAILS_PATH.open("w", encoding="utf-8-sig", newline="") as output_file:
        fields = list(detail_rows[0])
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    metric_labels = [
        "Faithfulness",
        "Answer Relevancy",
        "Answer Correctness",
        "Context Precision",
        "Context Recall",
        "Context Relevancy",
    ]
    in_scope_rows = [row for row in detail_rows if row["question_type"] != "out_of_scope"]
    out_of_scope_rows = [row for row in detail_rows if row["question_type"] == "out_of_scope"]

    def jev_averages(rows: list[dict[str, Any]]) -> dict[str, float | None]:
        averages = {}
        for metric_label in metric_labels:
            scores = [
                float(row["score"])
                for row in rows
                if row["metric"] == metric_label and row["score"] not in (None, "")
            ]
            averages[metric_label] = fmean(scores) if scores else None
        return averages

    per_type_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in in_scope_rows:
        per_type_rows[row["question_type_label"]].append(row)
    summary = {
        "golden_count": len(goldens),
        "evaluated_in_scope_count": len(
            {row["input"] for row in in_scope_rows}
        ),
        "out_of_scope_count": len(
            {row["input"] for row in out_of_scope_rows}
        ),
        "out_of_scope_jev_answer_correctness_average": jev_averages(out_of_scope_rows)[
            "Answer Correctness"
        ],
        "out_of_scope_exact_abstention_count": sum(
            baseline_rows[golden["input"]]["abstention_correct"] == "True"
            for golden in goldens
            if (golden.get("additional_metadata") or {}).get("question_type") == "out_of_scope"
        ),
        "k": 3,
        "evaluation_mode": "DeepEval system_one (Jev)",
        "correctness_metric": "JevEval",
        "metric_averages": jev_averages(in_scope_rows),
        "question_type_averages": {
            label: {
                "count": len({row["input"] for row in rows}),
                "metrics": jev_averages(rows),
            }
            for label, rows in per_type_rows.items()
        },
        "details_path": str(JEV_DETAILS_PATH),
    }
    JEV_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Jev 문항별 결과: {JEV_DETAILS_PATH}")
    print(f"Jev 평균 요약: {JEV_SUMMARY_PATH}")
    print(f"Jev 평가 문항: {summary['evaluated_in_scope_count']}개")
    print(f"문서 밖 Jev 정답 평균: {summary['out_of_scope_jev_answer_correctness_average']}")
    print(json.dumps(summary["metric_averages"], ensure_ascii=False))
    return summary


if __name__ == "__main__":
    evaluate_movie_golden_set()
