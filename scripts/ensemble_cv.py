from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.absa_pipeline import (  # noqa: E402
    EntityDataset,
    PairDataset,
    build_lexicon,
    decode_label,
    dedup_spans,
    get_device,
    match_lexicon_spans,
    pair_collate,
    predict_entities,
    save_csv_no_header,
    set_seed,
)
from src.common import QUAD_COLS, discover_data_paths, normalize_label_df, read_csv_utf8  # noqa: E402
from src.metrics import score_quadruples  # noqa: E402

Span = Tuple[int, int, str]


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_csv_floats(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_ints(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def span_key(span: Span | None):
    if span is None:
        return None
    return int(span[0]), int(span[1]), str(span[2])


def text_or_underscore(span: Span | None) -> str:
    return "_" if span is None else str(span[2])


def load_model_bundle(model_root: Path, prefix: str, device: torch.device) -> dict:
    entity_dir = model_root / f"{prefix}_entity"
    pair_dir = model_root / f"{prefix}_pair"
    if not entity_dir.exists() or not pair_dir.exists():
        raise FileNotFoundError(f"Missing model dirs for prefix={prefix}: {entity_dir} / {pair_dir}")

    entity_tokenizer = AutoTokenizer.from_pretrained(entity_dir, use_fast=True)
    entity_model = AutoModelForTokenClassification.from_pretrained(entity_dir).to(device)
    pair_tokenizer = AutoTokenizer.from_pretrained(pair_dir, use_fast=True)
    pair_model = AutoModelForSequenceClassification.from_pretrained(pair_dir).to(device)
    pair_model.eval()
    return {
        "name": prefix,
        "entity_model": entity_model,
        "entity_tokenizer": entity_tokenizer,
        "pair_model": pair_model,
        "pair_tokenizer": pair_tokenizer,
    }


@torch.no_grad()
def build_review_candidates(
    reviews_df: pd.DataFrame,
    model_bundles: Sequence[dict],
    weights: Sequence[float],
    asp_lexicon: Dict[str, List[str]],
    opi_lexicon: Dict[str, List[str]],
    max_length: int,
    batch_size: int,
) -> Dict[int, List[dict]]:
    device = get_device()

    entity_preds = []
    for bundle in model_bundles:
        entity_ds = EntityDataset(reviews_df, {}, bundle["entity_tokenizer"], max_length=max_length, with_labels=False)
        pred = predict_entities(bundle["entity_model"], entity_ds, batch_size=batch_size)
        entity_preds.append(pred)

    review_candidates: Dict[int, List[dict]] = {}
    wsum = float(sum(weights))
    num_labels = int(model_bundles[0]["pair_model"].config.num_labels)

    for row in tqdm(reviews_df.itertuples(index=False), total=len(reviews_df), desc="[Ensemble] candidate", leave=False):
        rid = int(row.id)
        text = str(row.Reviews)

        asp_spans: List[Span] = []
        opi_spans: List[Span] = []
        for pred in entity_preds:
            asp_spans.extend(pred.get(rid, {}).get("aspects", []))
            opi_spans.extend(pred.get(rid, {}).get("opinions", []))
        asp_spans.extend(match_lexicon_spans(text, asp_lexicon, max_hits=8))
        opi_spans.extend(match_lexicon_spans(text, opi_lexicon, max_hits=14))
        asp_spans = dedup_spans(sorted(asp_spans, key=lambda x: (x[0], x[1], len(x[2]))))
        opi_spans = dedup_spans(sorted(opi_spans, key=lambda x: (x[0], x[1], len(x[2]))))

        asp_cands: List[Span | None] = [None] + asp_spans[:10]
        if not opi_spans:
            opi_cands: List[Span | None] = [None]
        else:
            opi_cands = opi_spans[:14] + [None]

        pairs = [(a, o) for a in asp_cands for o in opi_cands]
        ex = [{"id": rid, "review": text, "aspect_span": a, "opinion_span": o, "label": 0} for a, o in pairs]
        prob_sum = np.zeros((len(ex), num_labels), dtype=np.float32)

        for bundle, w in zip(model_bundles, weights):
            ds = PairDataset(ex, bundle["pair_tokenizer"], max_length=max_length)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=pair_collate)
            offset = 0
            for batch in dl:
                logits = bundle["pair_model"](
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
                n = probs.shape[0]
                prob_sum[offset : offset + n] += float(w) * probs
                offset += n
            if offset != len(ex):
                raise RuntimeError(f"Pair batch size mismatch for rid={rid}, model={bundle['name']}")

        avg_probs = prob_sum / max(wsum, 1e-9)
        local: List[dict] = []
        for idx, (a_span, o_span) in enumerate(pairs):
            prob = avg_probs[idx]
            pred_label = int(np.argmax(prob))
            score_max = float(prob[pred_label])
            score_non_none = float(1.0 - prob[0])
            if pred_label == 0:
                continue
            cat, pol = decode_label(pred_label)
            local.append(
                {
                    "score_max": score_max,
                    "score_non_none": score_non_none,
                    "a_text": text_or_underscore(a_span),
                    "o_text": text_or_underscore(o_span),
                    "cat": cat,
                    "pol": pol,
                    "op_key": span_key(o_span),
                }
            )
        review_candidates[rid] = local
    return review_candidates


def decode_candidates(
    reviews_df: pd.DataFrame,
    review_candidates: Dict[int, List[dict]],
    pair_none_threshold: float,
    keep_topk_per_review: int,
    score_key: str = "score_max",
    opinion_dedup: bool = True,
) -> pd.DataFrame:
    rows: List[tuple] = []

    for row in reviews_df.itertuples(index=False):
        rid = int(row.id)
        local = [x for x in review_candidates.get(rid, []) if x[score_key] >= pair_none_threshold]
        if not local:
            rows.append((rid, "_", "_", "_", "_"))
            continue

        if opinion_dedup:
            best_by_opinion = {}
            for rec in local:
                op_key = rec["op_key"]
                if op_key not in best_by_opinion or rec[score_key] > best_by_opinion[op_key][score_key]:
                    best_by_opinion[op_key] = rec
            local2 = sorted(best_by_opinion.values(), key=lambda x: x[score_key], reverse=True)
        else:
            local2 = sorted(local, key=lambda x: x[score_key], reverse=True)
        seen = set()
        kept = 0
        for rec in local2:
            quad = (rid, rec["a_text"], rec["o_text"], rec["cat"], rec["pol"])
            if quad in seen:
                continue
            seen.add(quad)
            rows.append(quad)
            kept += 1
            if kept >= keep_topk_per_review:
                break

    pred_df = pd.DataFrame(rows, columns=["id", *QUAD_COLS])
    pred_df = pred_df.drop_duplicates(subset=["id", *QUAD_COLS]).sort_values(["id"]).reset_index(drop=True)
    return pred_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ensemble eval for saved ABSA checkpoints.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "macbert_seed2025.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        default="val",
        choices=["val", "test"],
        help="val: evaluate on a CV fold; test: predict Test_reviews.csv.",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-prefixes", type=str, default="macbert_s42,fold0")
    parser.add_argument("--weights", type=str, default="1.0,1.0")
    parser.add_argument("--model-root", type=Path, default=ROOT / "outputs" / "models")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument("--th-grid", type=str, default="0.60,0.64,0.68,0.72,0.76")
    parser.add_argument("--topk-grid", type=str, default="4,5,6,7")
    parser.add_argument(
        "--score-key",
        type=str,
        default="score_max",
        choices=["score_max", "score_non_none"],
        help="Use score_max or score_non_none as threshold/ranking score.",
    )
    parser.add_argument(
        "--disable-opinion-dedup",
        action="store_true",
        help="Disable opinion-level best-one dedup before topk selection.",
    )
    parser.add_argument(
        "--pair-none-threshold",
        type=float,
        default=None,
        help="Override pair_none_threshold when not tuning.",
    )
    parser.add_argument(
        "--keep-topk-per-review",
        type=int,
        default=None,
        help="Override keep_topk_per_review when not tuning.",
    )
    parser.add_argument("--save-pred", type=Path, default=ROOT / "outputs" / "oof" / "ensemble_fold0_pred.csv")
    parser.add_argument("--save-report", type=Path, default=ROOT / "reports" / "ensemble_fold0_metrics.json")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    set_seed(int(cfg["seed"]))
    max_length = int(cfg["data"]["max_length"])
    n_splits = int(cfg["data"]["n_splits"])
    kfold_seed = int(cfg["data"].get("kfold_seed", cfg["seed"]))
    batch_size = int(args.batch_size)

    model_prefixes = [x.strip() for x in args.model_prefixes.split(",") if x.strip()]
    weights = parse_csv_floats(args.weights)
    if len(weights) == 1 and len(model_prefixes) > 1:
        weights = weights * len(model_prefixes)
    if len(weights) != len(model_prefixes):
        raise ValueError(f"weights count ({len(weights)}) != model count ({len(model_prefixes)})")

    data_paths = discover_data_paths(ROOT)
    reviews = read_csv_utf8(data_paths.train_reviews)
    labels = normalize_label_df(read_csv_utf8(data_paths.train_labels))
    labels = labels.drop_duplicates(subset=["id", *QUAD_COLS]).reset_index(drop=True)

    if args.mode == "val":
        folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=kfold_seed).split(reviews["id"].values))
        tr_idx, va_idx = folds[int(args.fold)]
        tr_ids = set(reviews.iloc[tr_idx]["id"].tolist())
        va_ids = set(reviews.iloc[va_idx]["id"].tolist())
        tr_reviews = reviews[reviews["id"].isin(tr_ids)].reset_index(drop=True)
        target_reviews = reviews[reviews["id"].isin(va_ids)].reset_index(drop=True)
        tr_labels = labels[labels["id"].isin(tr_ids)].reset_index(drop=True)
        target_gold = labels[labels["id"].isin(va_ids)].reset_index(drop=True)
    else:
        test_reviews = read_csv_utf8(data_paths.test_reviews)
        tr_reviews = reviews
        target_reviews = test_reviews
        tr_labels = labels
        target_gold = None

    asp_lex = build_lexicon(tr_labels, "AspectTerms", min_freq=2, max_per_char=80)
    opi_lex = build_lexicon(tr_labels, "OpinionTerms", min_freq=2, max_per_char=80)

    device = get_device()
    bundles = []
    for prefix in model_prefixes:
        print(f"[Load] {prefix}")
        bundles.append(load_model_bundle(args.model_root, prefix, device))

    if args.mode == "val":
        print(
            f"[Data] fold={args.fold} train_reviews={len(tr_reviews)} val_reviews={len(target_reviews)} "
            f"train_labels={len(tr_labels)} val_labels={len(target_gold)}"
        )
    else:
        print(
            f"[Data] mode=test train_reviews={len(tr_reviews)} test_reviews={len(target_reviews)} "
            f"train_labels={len(tr_labels)}"
        )
    print(f"[Ensemble] models={model_prefixes} weights={weights}")
    review_candidates = build_review_candidates(
        reviews_df=target_reviews,
        model_bundles=bundles,
        weights=weights,
        asp_lexicon=asp_lex,
        opi_lexicon=opi_lex,
        max_length=max_length,
        batch_size=batch_size,
    )

    default_threshold = float(cfg["inference"]["pair_none_threshold"])
    default_topk = int(cfg["inference"]["keep_topk_per_review"])
    fixed_threshold = (
        float(args.pair_none_threshold) if args.pair_none_threshold is not None else default_threshold
    )
    fixed_topk = int(args.keep_topk_per_review) if args.keep_topk_per_review is not None else default_topk

    if args.mode == "val" and args.tune_threshold:
        th_grid = parse_csv_floats(args.th_grid)
        topk_grid = parse_csv_ints(args.topk_grid)
    else:
        th_grid = [fixed_threshold]
        topk_grid = [fixed_topk]

    best_score = None
    best_pred = None
    best_params = None
    for th in th_grid:
        for topk in topk_grid:
            pred_df = decode_candidates(
                reviews_df=target_reviews,
                review_candidates=review_candidates,
                pair_none_threshold=th,
                keep_topk_per_review=topk,
                score_key=args.score_key,
                opinion_dedup=not args.disable_opinion_dedup,
            )
            if args.mode == "val":
                score = score_quadruples(pred_df[["id", *QUAD_COLS]], target_gold[["id", *QUAD_COLS]])
                print(
                    f"[Tune] th={th:.3f} topk={topk} "
                    f"P={score.precision:.5f} R={score.recall:.5f} F1={score.f1:.5f}"
                )
                if best_score is None or score.f1 > best_score.f1:
                    best_score = score
                    best_pred = pred_df
                    best_params = {"pair_none_threshold": float(th), "keep_topk_per_review": int(topk)}
            else:
                best_pred = pred_df
                best_params = {"pair_none_threshold": float(th), "keep_topk_per_review": int(topk)}

    if best_pred is None or best_params is None:
        raise RuntimeError("No prediction generated.")

    save_csv_no_header(best_pred[["id", *QUAD_COLS]], args.save_pred)
    report = {
        "mode": args.mode,
        "fold": int(args.fold) if args.mode == "val" else None,
        "models": model_prefixes,
        "weights": weights,
        "score_key": args.score_key,
        "opinion_dedup": bool(not args.disable_opinion_dedup),
        "best_params": best_params,
        "pred_count": int(len(best_pred)),
        "pred_path": str(args.save_pred),
    }
    if args.mode == "val":
        if best_score is None:
            raise RuntimeError("No validation score produced.")
        report.update(
            {
                "precision": best_score.precision,
                "recall": best_score.recall,
                "f1": best_score.f1,
                "gold_count": best_score.gold_count,
                "hit_count": best_score.hit_count,
            }
        )
    args.save_report.parent.mkdir(parents=True, exist_ok=True)
    args.save_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== Ensemble Summary =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved pred: {args.save_pred}")
    print(f"Saved report: {args.save_report}")


if __name__ == "__main__":
    main()
