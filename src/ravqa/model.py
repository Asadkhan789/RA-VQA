from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from .data import VQARecord, infer_question_type
from .features import EPS, FeatureRecord, l2_normalize


@dataclass
class Evidence:
    evidence_id: str
    image_id: str
    question: str
    answer: str
    weight: float
    similarity: float
    role: str
    cues: dict


@dataclass
class Prediction:
    question: str
    image_id: str
    answer: str
    ground_truth: str | None
    abstained: bool
    confidence: float
    retrieval_uncertainty: float
    segmentation_uncertainty: float
    distribution: dict[str, float]
    supporting: list[Evidence]
    competing: list[Evidence]
    verification_score: float
    claim_scores: dict[str, float]
    reason: str
    generated_answer: str = ""


def question_weights(question: str) -> tuple[float, float, float]:
    q = question.lower()
    if any(x in q for x in ("color", "red", "yellow", "white", "green", "black")):
        return 0.3, 0.2, 0.5
    if any(x in q for x in ("shape", "round", "flat", "size", "large", "small", "area")):
        return 0.3, 0.5, 0.2
    return 0.5, 0.3, 0.2


def entropy(distribution: dict[str, float]) -> float:
    values = np.array(list(distribution.values()), dtype=np.float32)
    if len(values) <= 1:
        return 0.0
    h = -float(np.sum(values * np.log(values + EPS)))
    return h / np.log(len(values))


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float32)
    corr = np.asarray(correct, dtype=np.float32)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        hi = lo + 1.0 / bins
        mask = (conf > lo) & (conf <= hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += float(mask.mean() * abs(corr[mask].mean() - conf[mask].mean()))
    return ece


class RAVQARetriever:
    def __init__(
        self,
        features: list[FeatureRecord],
        k_dense: int = 50,
        kappa: float = 10.0,
        epsilon: float = 0.1,
        tau: float = 0.15,
        tau_retr: float = 0.98,
        tau_cf: float = 0.75,
        tau_v: float = 0.20,
        max_evidence: int = 40,
        use_faiss: bool = False,
        fixed_beta: float | None = None,
        equal_view_weights: bool = False,
        fixed_k_retrieval: int | None = None,
        no_competing_evidence: bool = False,
    ):
        self.features = features
        self.k_dense = k_dense
        self.kappa = kappa
        self.epsilon = epsilon
        self.tau = tau
        self.tau_retr = tau_retr
        self.tau_cf = tau_cf
        self.tau_v = tau_v
        self.max_evidence = max_evidence
        self.use_faiss = use_faiss
        self.fixed_beta = fixed_beta
        self.equal_view_weights = equal_view_weights
        self.fixed_k_retrieval = fixed_k_retrieval
        self.no_competing_evidence = no_competing_evidence
        self.embeddings = np.vstack([f.embedding for f in features]).astype(np.float32)
        self.nn = None
        self.index = None
        self._build_index()
        self.answers = [f.record.answer for f in features]
        self.answer_priors = self._answer_priors()
        self.qhat = 1.0
        self.calibrator: LogisticRegression | None = None

    def _build_index(self) -> None:
        if self.use_faiss:
            try:
                import faiss

                dim = int(self.embeddings.shape[1])
                # FAISS HNSW matches the paper, but the Windows faiss-cpu build can
                # segfault on repeated full-split searches. Flat IP keeps FAISS-based
                # cosine retrieval exact and stable for the dataset scale here.
                self.index = faiss.IndexFlatIP(dim)
                self.index.add(self.embeddings)
                self.nn = None
                return
            except Exception as exc:
                print(f"FAISS unavailable, falling back to sklearn NearestNeighbors: {exc}")
                self.use_faiss = False
                self.index = None
        self.nn = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn.fit(self.embeddings)

    def _answer_priors(self) -> dict[str, float]:
        priors: dict[str, float] = {}
        for answer in self.answers:
            priors[answer] = priors.get(answer, 0.0) + 1.0
        total = sum(priors.values())
        return {k: v / total for k, v in priors.items()}

    def fit_similarity_calibration(self, cal_features: list[FeatureRecord]) -> None:
        scores: list[float] = []
        for query in cal_features:
            candidates = self._candidate_indices(query, exclude_image_id=query.record.image_id)
            same = [
                self._combined_similarity(query, self.features[i])
                for i in candidates
                if self.features[i].record.answer == query.record.answer
                and self.features[i].record.question_type == query.record.question_type
            ]
            if not same:
                same = [
                    self._combined_similarity(query, self.features[i])
                    for i in candidates
                    if self.features[i].record.answer == query.record.answer
                ]
            if same:
                scores.append(1.0 - max(same))
        if scores:
            self.qhat = float(np.quantile(scores, 1.0 - self.epsilon))
        else:
            self.qhat = 1.0

    def fit_confidence_calibrator(self, cal_features: list[FeatureRecord]) -> None:
        xs: list[list[float]] = []
        ys: list[int] = []
        for query in cal_features:
            pred = self.predict(query, ground_truth=query.record.answer, use_calibrator=False)
            if pred.abstained or not pred.distribution:
                continue
            p_hat = max(pred.distribution.values())
            sorted_probs = sorted(pred.distribution.values(), reverse=True)
            margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
            xs.append([
                float(np.log(np.clip(p_hat, 1e-6, 1 - 1e-6) / np.clip(1 - p_hat, 1e-6, 1))),
                1.0 - pred.segmentation_uncertainty,
                -pred.retrieval_uncertainty,
                margin,
            ])
            ys.append(int(pred.answer == query.record.answer))
        if len(set(ys)) == 2:
            self.calibrator = LogisticRegression(max_iter=200).fit(xs, ys)

    def _candidate_indices(self, query: FeatureRecord, exclude_image_id: str | None = None) -> list[int]:
        k = min(len(self.features), max(1, self.k_dense))
        if self.index is not None:
            _, indices = self.index.search(query.embedding.reshape(1, -1).astype(np.float32), k)
        else:
            _, indices = self.nn.kneighbors(query.embedding.reshape(1, -1), n_neighbors=k)
        out = []
        for idx in indices[0].tolist():
            if exclude_image_id and self.features[idx].record.image_id == exclude_image_id:
                continue
            out.append(idx)
        return out

    def _combined_similarity(self, query: FeatureRecord, candidate: FeatureRecord) -> float:
        beta = self.fixed_beta if self.fixed_beta is not None else 1.0 - query.u_seg
        s_global = float(np.dot(query.views["global"], candidate.views["global"]))
        s_crop = float(np.dot(query.views["crop"], candidate.views["crop"]))
        s_lesion = float(np.dot(query.views["lesion"], candidate.views["lesion"]))
        s_vis = beta * s_lesion + ((1.0 - beta) / 2.0) * (s_crop + s_global)
        s_shape = float(np.dot(query.views["shape"], candidate.views["shape"]))
        s_color = float(np.dot(query.views["color"], candidate.views["color"]))
        if self.equal_view_weights:
            lam_vis, lam_shape, lam_color = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
        else:
            lam_vis, lam_shape, lam_color = question_weights(query.record.question)
        adj_shape = beta * lam_shape
        adj_color = beta * lam_color
        adj_vis = lam_vis + (1.0 - beta) * (lam_shape + lam_color)
        return float(adj_vis * s_vis + adj_shape * s_shape + adj_color * s_color)

    def _confidence_from_distribution(self, query: FeatureRecord, dist: dict[str, float], u_retr: float) -> float:
        p_hat = max(dist.values()) if dist else 0.0
        heuristic = p_hat * (1.0 - query.u_seg)
        if self.calibrator is None or not dist:
            return float(heuristic)
        sorted_probs = sorted(dist.values(), reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        x = np.array(
            [[
                float(np.log(np.clip(p_hat, 1e-6, 1 - 1e-6) / np.clip(1 - p_hat, 1e-6, 1))),
                1.0 - query.u_seg,
                -u_retr,
                margin,
            ]],
            dtype=np.float32,
        )
        return float(self.calibrator.predict_proba(x)[0, 1])

    def predict(
        self,
        query: FeatureRecord,
        ground_truth: str | None = None,
        use_calibrator: bool = True,
    ) -> Prediction:
        candidates = self._candidate_indices(query, exclude_image_id=query.record.image_id)
        scored = [(i, self._combined_similarity(query, self.features[i])) for i in candidates]
        same_question = [
            x for x in scored if self.features[x[0]].record.question.strip().lower() == query.record.question.strip().lower()
        ]
        if len(same_question) >= 3:
            scored = same_question
        else:
            same_type = [x for x in scored if self.features[x[0]].record.question_type == query.record.question_type]
            if len(same_type) >= 3:
                scored = same_type
        if self.fixed_k_retrieval is not None:
            selected = sorted(scored, key=lambda x: x[1], reverse=True)[: min(self.fixed_k_retrieval, len(scored))]
        else:
            selected = [(i, s) for i, s in scored if 1.0 - s <= self.qhat]
            if not selected:
                selected = sorted(scored, key=lambda x: x[1], reverse=True)[: min(5, len(scored))]
        selected = sorted(selected, key=lambda x: x[1], reverse=True)[: self.max_evidence]
        if not selected:
            return Prediction(
                question=query.record.question,
                image_id=query.record.image_id,
                answer="abstain",
                ground_truth=ground_truth,
                abstained=True,
                confidence=0.0,
                retrieval_uncertainty=1.0,
                segmentation_uncertainty=query.u_seg,
                distribution={},
                supporting=[],
                competing=[],
                verification_score=0.0,
                claim_scores={},
                reason="no calibrated evidence",
            )

        weights = np.array([np.exp(-self.kappa * (1.0 - s)) for _, s in selected], dtype=np.float64)
        totals: dict[str, float] = {}
        for (idx, _), weight in zip(selected, weights):
            answer = self.features[idx].record.answer
            prior = self.answer_priors.get(answer, 1.0)
            totals[answer] = totals.get(answer, 0.0) + float(weight / (prior + EPS))
        denom = sum(totals.values()) + EPS
        dist = {k: v / denom for k, v in totals.items()}
        answer = max(dist, key=dist.get)
        u_retr = entropy(dist)
        confidence = self._confidence_from_distribution(query, dist, u_retr) if use_calibrator else max(dist.values()) * (1 - query.u_seg)

        total_weight = float(weights.sum() + EPS)
        comp_pressure = 0.0 if self.no_competing_evidence else max(
            [float(weights[[self.features[idx].record.answer == a for idx, _ in selected]].sum() / total_weight) for a in dist if a != answer]
            or [0.0]
        )
        verification_score = float(
            weights[[self.features[idx].record.answer == answer for idx, _ in selected]].sum() / total_weight
        )
        claim_scores = {f"answer_is_{answer}": verification_score}
        abstained = bool(
            confidence < self.tau
            or u_retr > self.tau_retr
            or comp_pressure > self.tau_cf
            or verification_score < self.tau_v
        )
        reason = "answered"
        if abstained:
            reason = (
                f"selective abstention: confidence={confidence:.3f}, u_retr={u_retr:.3f}, "
                f"comp_pressure={comp_pressure:.3f}, verification={verification_score:.3f}"
            )

        evidence: list[Evidence] = []
        for rank, ((idx, sim), weight) in enumerate(zip(selected, weights), start=1):
            feat = self.features[idx]
            role = "supporting" if feat.record.answer == answer or self.no_competing_evidence else "competing"
            cues = dict(feat.cues)
            cues["question_type"] = infer_question_type(feat.record.question)
            evidence.append(
                Evidence(
                    evidence_id=f"E{rank}",
                    image_id=feat.record.image_id,
                    question=feat.record.question,
                    answer=feat.record.answer,
                    weight=float(weight),
                    similarity=float(sim),
                    role=role,
                    cues=cues,
                )
            )

        return Prediction(
            question=query.record.question,
            image_id=query.record.image_id,
            answer="abstain" if abstained else answer,
            ground_truth=ground_truth,
            abstained=abstained,
            confidence=float(confidence),
            retrieval_uncertainty=float(u_retr),
            segmentation_uncertainty=float(query.u_seg),
            distribution={k: float(v) for k, v in sorted(dist.items(), key=lambda x: x[1], reverse=True)},
            supporting=[e for e in evidence if e.role == "supporting"],
            competing=[e for e in evidence if e.role == "competing"],
            verification_score=verification_score,
            claim_scores=claim_scores,
            reason=reason,
        )

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as f:
            pickle.dump(self, f)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["nn"] = None
        state["index"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.fixed_beta = getattr(self, "fixed_beta", None)
        self.equal_view_weights = getattr(self, "equal_view_weights", False)
        self.fixed_k_retrieval = getattr(self, "fixed_k_retrieval", None)
        self.no_competing_evidence = getattr(self, "no_competing_evidence", False)
        self._build_index()

    @staticmethod
    def load(path: str | Path) -> "RAVQARetriever":
        with Path(path).open("rb") as f:
            return pickle.load(f)
