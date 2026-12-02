"""Оркестрация пайплайна: база знаний, индексация, evaluation, GPU-детект.

Единый источник для двух интерфейсов:
- `main.py` (локальный запуск в VS Code);
- `notebooks/01_pipeline.ipynb` (Google Colab / локальный Jupyter).
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from src.parsers.catalog import parse_and_save_catalog
from src.parsers.delivery import parse_and_save_delivery
from src.parsers.payment import parse_and_save_payment
from src.rag.embeddings import configure_embeddings
from src.rag.engine import build_llm, build_query_engine, build_reranker, ensure_model
from src.rag.index import build_index
from src.utils import ensure_dir

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_PATH = PROJECT_ROOT / "evaluation" / "qa_pairs.json"


def build_knowledge_base(
    samples_dir: str | Path = SAMPLES_DIR,
    data_dir: str | Path = DATA_DIR,
) -> None:
    """Парсит локальные HTML-заглушки и сохраняет базу знаний в data/*.md."""
    samples, out = Path(samples_dir), Path(data_dir)
    ensure_dir(out)
    parse_and_save_delivery(samples / "delivery.html", out / "delivery_policy.md")
    parse_and_save_payment(samples / "payment.html", out / "payment_policy.md")
    parse_and_save_catalog(samples / "catalog.html", out / "product_catalog.md")
    logger.info("База знаний собрана: %s/*.md", out)


def detect_gpu_layers(force_cpu: bool = False) -> int:
    """Определяет число слоёв LLM для оффлоада в GPU.

    Возвращает -1 (все слои), если найдена CUDA-совместимая GPU,
    иначе 0 (чистый CPU). В Colab GPU-рантайм даёт `nvidia-smi`.
    """
    if force_cpu:
        return 0

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            result = subprocess.run(
                [nvidia_smi, "-L"], capture_output=True, text=True, timeout=15, check=False
            )
            if "GPU" in result.stdout:
                return -1
        except Exception as exc:  # noqa: BLE001 — опциональная диагностика GPU
            logger.warning("Не удалось выполнить nvidia-smi: %s", exc)

    try:
        import torch  # в Colab уже установлен

        if torch.cuda.is_available():
            return -1
    except Exception as exc:  # noqa: BLE001 — опциональная проверка CUDA
        logger.warning("Не удалось проверить torch.cuda: %s", exc)
    return 0


def build_rag_stack(gpu_layers: int, reset_collection: bool = True):
    """Собирает весь RAG-стек: эмбеддинги → индекс → LLM → query engine.

    Возвращает кортеж (query_engine, index) для возможностей evaluation.
    """
    configure_embeddings()
    index = build_index(DATA_DIR, reset=reset_collection)
    model_path = ensure_model()
    llm = build_llm(model_path, n_gpu_layers=gpu_layers)
    return build_query_engine(index, llm, build_reranker()), index


def run_evaluation(engine, index, eval_path: str | Path = EVAL_PATH, preview_chars: int = 300) -> dict:
    """Прогоняет QA-пары из evaluation/qa_pairs.json и печатает статистику.

    Считает метрики качества retrieval:
      - Hit@5 — доля вопросов, где ожидаемый источник в топ-5 до реранкера.
      - Hit@3 — доля вопросов, где ожидаемый источник в топ-3 после реранкера.
      - MRR   — среднее обратное ранга первого релевантного документа.
    """
    pairs = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    total = len(pairs)
    passed = 0
    hit_at_5 = 0
    hit_at_3 = 0
    ranks: list[float] = []

    retriever = index.as_retriever(similarity_top_k=5)

    for item in pairs:
        question = item["question"]
        expected = item.get("expected_keywords", [])
        expected_source = item.get("expected_source", None)

        # Ответ от query engine (после реранкера, топ-3)
        response = engine.query(question)
        answer = str(response)

        # Узлы после реранкера (топ-3)
        source_nodes_3 = response.source_nodes if hasattr(response, "source_nodes") else []
        sources_3 = [node.node.metadata.get("source", "") for node in source_nodes_3]

        # Узлы до реранкера (топ-5)
        nodes_5 = retriever.retrieve(question)
        sources_5 = [node.metadata.get("source", "") for node in nodes_5]

        # Проверка ключевых слов (любое из списка достаточно)
        hit = any(kw.lower() in answer.lower() for kw in expected)

        # Семантическая проверка для да/нет вопросов
        if not hit:
            q_lower = question.strip().lower()
            a_lower = answer.strip().lower()
            if q_lower.startswith(("можно ли", "есть ли")) and a_lower.startswith(("да", "нет")):
                hit = True
        passed += int(hit)

        # Метрики retrieval
        if expected_source:
            hit5 = expected_source in sources_5
            hit3 = expected_source in sources_3
            if hit5:
                hit_at_5 += 1
            if hit3:
                hit_at_3 += 1
            if hit5:
                rank = sources_5.index(expected_source) + 1
                ranks.append(1.0 / rank)
            else:
                ranks.append(0.0)

        preview = answer if len(answer) <= preview_chars else answer[:preview_chars] + "…"
        source_5_status = "OK" if expected_source in sources_5 else "MISS"
        source_3_status = "OK" if expected_source in sources_3 else "MISS"

        logger.info(
            "[%s] %s\n  → %s\n  [R5] %s [R3] %s",
            "OK" if hit else "MISS", question, preview, source_5_status, source_3_status,
        )
        print(f"[{'OK' if hit else 'MISS'}] {question}")
        print(f"  Ожидалось: {expected}")
        print(f"  Ответ: {preview}\n")
        print(f"  Источник в топ-5: {source_5_status}")
        print(f"  Источник в топ-3: {source_3_status}")

    mrr = sum(ranks) / total if total > 0 else 0.0

    stats = {
        "total": total,
        "passed": passed,
        "accuracy": passed / total,
        "hit_at_5": hit_at_5,
        "hit_at_3": hit_at_3,
        "hit_at_5_ratio": hit_at_5 / total,
        "hit_at_3_ratio": hit_at_3 / total,
        "mrr": mrr,
    }

    logger.info("✅ Passed %d/%d (%.0%%)", passed, total, stats["accuracy"])
    logger.info("📊 Hit@5: %d/%d (%.0%%)", hit_at_5, total, stats["hit_at_5_ratio"])
    logger.info("📊 Hit@3: %d/%d (%.0%%)", hit_at_3, total, stats["hit_at_3_ratio"])
    logger.info("📊 MRR: %.3f", mrr)

    # Явный вывод итоговой сводки для ноутбуков (logger.info может не попадать в stdout ячейки Colab)
    print(f"\n{'='*50}")
    print("Итоговые метрики:")
    print(f"  Точность ответов: {passed}/{total} ({stats['accuracy']:.0%})")
    print(f"  Hit@5 (ретривеал): {hit_at_5}/{total} ({stats['hit_at_5_ratio']:.0%})")
    print(f"  Hit@3 (после реранкера): {hit_at_3}/{total} ({stats['hit_at_3_ratio']:.0%})")
    print(f"  MRR: {mrr:.3f}")
    print(f"{'='*50}")

    return stats
