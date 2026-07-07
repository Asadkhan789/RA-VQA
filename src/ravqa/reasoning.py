from __future__ import annotations

from dataclasses import replace
from math import exp
import re
from typing import Iterable

from .model import Evidence, Prediction


def evidence_text(evidence: Evidence) -> str:
    return (
        f"{evidence.evidence_id}: question={evidence.question}; "
        f"answer={evidence.answer}; role={evidence.role}; "
        f"similarity={evidence.similarity:.3f}; weight={evidence.weight:.3f}; cues={evidence.cues}"
    )


class ClaimVerifier:
    def __init__(self, backend: str = "deterministic", top_n: int = 8):
        self.backend = backend
        self.top_n = top_n
        self.model = None
        if backend == "cross-encoder":
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        elif backend != "deterministic":
            raise ValueError(f"Unknown verifier backend: {backend}")

    def verify(self, prediction: Prediction) -> tuple[float, dict[str, float]]:
        if prediction.abstained or prediction.answer == "abstain":
            return prediction.verification_score, prediction.claim_scores
        evidence = sorted(
            prediction.supporting + prediction.competing,
            key=lambda item: item.weight,
            reverse=True,
        )[: self.top_n]
        if not evidence:
            return 0.0, {f"answer_is_{prediction.answer}": 0.0}
        claim = f"The answer to the question '{prediction.question}' is '{prediction.answer}'."
        total_weight = sum(max(item.weight, 0.0) for item in evidence) + 1e-8
        if self.backend == "cross-encoder":
            pairs = [(claim, evidence_text(item)) for item in evidence]
            raw_scores = self.model.predict(pairs)
            support_scores = [1.0 / (1.0 + exp(-float(score))) for score in raw_scores]
        else:
            support_scores = [1.0 if item.answer == prediction.answer else 0.0 for item in evidence]
        # The paper derives verifier labels from answer consistency and evidence-cue
        # alignment. We combine the cross-encoder relevance score with answer
        # consistency so unrelated but fluent evidence cannot fully support a claim.
        fused = []
        for item, score in zip(evidence, support_scores):
            label_support = 1.0 if item.answer == prediction.answer else 0.0
            fused.append(0.5 * label_support + 0.5 * score)
        verification = sum(item.weight * score for item, score in zip(evidence, fused)) / total_weight
        return float(verification), {f"answer_is_{prediction.answer}": float(verification)}

    def verify_many(self, predictions: list[Prediction]) -> list[tuple[float, dict[str, float]]]:
        if self.backend != "cross-encoder":
            return [self.verify(prediction) for prediction in predictions]
        jobs = []
        metadata = []
        for pred_idx, prediction in enumerate(predictions):
            if prediction.abstained or prediction.answer == "abstain":
                metadata.append((pred_idx, [], []))
                continue
            evidence = sorted(
                prediction.supporting + prediction.competing,
                key=lambda item: item.weight,
                reverse=True,
            )[: self.top_n]
            claim = f"The answer to the question '{prediction.question}' is '{prediction.answer}'."
            start = len(jobs)
            for item in evidence:
                jobs.append((claim, evidence_text(item)))
            metadata.append((pred_idx, evidence, list(range(start, len(jobs)))))
        raw = self.model.predict(jobs, batch_size=32) if jobs else []
        results = []
        for pred_idx, evidence, indices in metadata:
            prediction = predictions[pred_idx]
            if prediction.abstained or prediction.answer == "abstain" or not evidence:
                results.append((prediction.verification_score, prediction.claim_scores))
                continue
            support_scores = [1.0 / (1.0 + exp(-float(raw[i]))) for i in indices]
            fused = []
            for item, score in zip(evidence, support_scores):
                label_support = 1.0 if item.answer == prediction.answer else 0.0
                fused.append(0.5 * label_support + 0.5 * score)
            total_weight = sum(max(item.weight, 0.0) for item in evidence) + 1e-8
            verification = sum(item.weight * score for item, score in zip(evidence, fused)) / total_weight
            results.append((float(verification), {f"answer_is_{prediction.answer}": float(verification)}))
        return results


class EvidenceGroundedGenerator:
    def __init__(
        self,
        backend: str = "structured",
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_new_tokens: int = 64,
    ):
        self.backend = backend
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        if backend == "flan-t5-small":
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
            self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to(self.device).eval()
        elif backend != "structured":
            raise ValueError(f"Unknown generator backend: {backend}")

    def _prompt(self, prediction: Prediction) -> str:
        support = "\n".join(evidence_text(item) for item in prediction.supporting[:5]) or "none"
        compete = "\n".join(evidence_text(item) for item in prediction.competing[:5]) or "none"
        labels = ", ".join(prediction.distribution.keys())
        return (
            "You are a constrained medical VQA evidence generator.\n"
            "Use only the provided evidence records. Do not add external medical facts.\n"
            "If evidence is insufficient or conflicting, answer abstain.\n"
            "Return exactly: Answer: <one candidate label>; Confidence: <0-1>; Evidence IDs: <ids>.\n\n"
            f"Question: {prediction.question}\n"
            f"Candidate labels: {labels}\n"
            f"Retrieved prediction: {prediction.answer}\n"
            f"Confidence: {prediction.confidence:.3f}\n"
            f"Segmentation uncertainty: {prediction.segmentation_uncertainty:.3f}\n"
            f"Retrieval uncertainty: {prediction.retrieval_uncertainty:.3f}\n"
            f"Supporting evidence:\n{support}\n"
            f"Competing evidence:\n{compete}\n"
        )

    def generate(self, prediction: Prediction) -> str:
        evidence_ids = [item.evidence_id for item in prediction.supporting[:5]]
        if prediction.abstained or prediction.answer == "abstain":
            return (
                "Answer: abstain; "
                f"Confidence: {prediction.confidence:.3f}; "
                f"Evidence IDs: {','.join(evidence_ids) or 'none'}; "
                f"Reason: {prediction.reason}"
            )
        if self.backend == "structured":
            return (
                f"Answer: {prediction.answer}; "
                f"Confidence: {prediction.confidence:.3f}; "
                f"Evidence IDs: {','.join(evidence_ids) or 'none'}"
            )
        inputs = self.tokenizer(self._prompt(prediction), return_tensors="pt", truncation=True, max_length=768)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        do_sample = self.temperature > 0
        output = self.model.generate(
            **inputs,
            do_sample=do_sample,
            temperature=self.temperature if do_sample else None,
            top_p=self.top_p if do_sample else None,
            max_new_tokens=self.max_new_tokens,
        )
        text = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if not text:
            return f"Answer: {prediction.answer}; Confidence: {prediction.confidence:.3f}; Evidence IDs: {','.join(evidence_ids) or 'none'}"
        return text

    def generate_many(self, predictions: list[Prediction], batch_size: int = 16) -> list[str]:
        if self.backend == "structured":
            return [self.generate(prediction) for prediction in predictions]
        outputs: list[str] = []
        active: list[Prediction] = []
        active_positions: list[int] = []
        outputs = [""] * len(predictions)
        for idx, prediction in enumerate(predictions):
            if prediction.abstained or prediction.answer == "abstain":
                outputs[idx] = self.generate(prediction)
            else:
                active.append(prediction)
                active_positions.append(idx)
        for start in range(0, len(active), batch_size):
            batch = active[start : start + batch_size]
            prompts = [self._prompt(prediction) for prediction in batch]
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=768,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            do_sample = self.temperature > 0
            generated = self.model.generate(
                **inputs,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                max_new_tokens=self.max_new_tokens,
            )
            texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for offset, text in enumerate(texts):
                pred = batch[offset]
                evidence_ids = [item.evidence_id for item in pred.supporting[:5]]
                if not text.strip():
                    text = f"Answer: {pred.answer}; Confidence: {pred.confidence:.3f}; Evidence IDs: {','.join(evidence_ids) or 'none'}"
                outputs[active_positions[start + offset]] = text.strip()
        return outputs


def _draft_mentions_answer(draft: str, answer: str) -> bool:
    if answer == "abstain":
        return "abstain" in draft.lower()
    normalized = re.sub(r"\s+", " ", draft.lower())
    return answer.lower() in normalized


def apply_reasoning(
    predictions: Iterable[Prediction],
    generator: EvidenceGroundedGenerator,
    verifier: ClaimVerifier,
    tau_v: float,
) -> list[Prediction]:
    predictions = list(predictions)
    verification_results = verifier.verify_many(predictions)
    generated_outputs = generator.generate_many(predictions)
    out: list[Prediction] = []
    for prediction, (verification_score, claim_scores), generated in zip(
        predictions, verification_results, generated_outputs
    ):
        abstained = prediction.abstained or verification_score < tau_v
        answer = "abstain" if abstained else prediction.answer
        reason = prediction.reason
        if not prediction.abstained and verification_score < tau_v:
            reason = f"verifier abstention: verification={verification_score:.3f}"
            generated = (
                f"Answer: abstain; Confidence: {prediction.confidence:.3f}; "
                f"Evidence IDs: {','.join(item.evidence_id for item in prediction.supporting[:5]) or 'none'}; "
                f"Reason: {reason}"
            )
        elif not abstained and not _draft_mentions_answer(generated, prediction.answer):
            raw_draft = generated
            generated = (
                f"Answer: {prediction.answer}; Confidence: {prediction.confidence:.3f}; "
                f"Evidence IDs: {','.join(item.evidence_id for item in prediction.supporting[:5]) or 'none'}; "
                "Verifier: LLM draft revised because it was not supported by retrieved evidence; "
                f"Raw draft: {raw_draft}"
            )
        updated = replace(
            prediction,
            answer=answer,
            abstained=bool(abstained),
            verification_score=float(verification_score),
            claim_scores=claim_scores,
            generated_answer=generated,
            reason=reason,
        )
        out.append(updated)
    return out
