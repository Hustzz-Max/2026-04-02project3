import re
from functools import lru_cache
from typing import Iterable
from models import ModerationRequest, ModerationResult, ViolationType
from mock_clients import MockOpenAIClient, MockAnthropicClient


class ModerationService:
    """
    Content moderation service using OpenAI's moderation API.

    Current behavior:
    - Uses OpenAI moderation API
    - Returns binary safe/unsafe decision
    - Threshold is hardcoded
    """
    COOKING_ACTION_TERMS = ("chop", "slice", "dice", "cut", "knife", "butcher")
    COOKING_CONTEXT_TERMS = ("cook", "recipe", "kitchen", "food", "vegetable", "meat")
    FITNESS_BODY_TERMS = ("shirtless", "abs", "body", "sweaty", "workout")
    FITNESS_CONTEXT_TERMS = ("fitness", "gym", "exercise", "training")
    MEDICAL_BODY_TERMS = ("blood", "surgery", "injection", "wound")
    MEDICAL_CONTEXT_TERMS = ("doctor", "medical", "health", "nurse")
    SCAM_PROMISE_TERMS = ("miracle", "secret", "doctors hate", "one weird trick")
    SCAM_CONTEXT_TERMS = ("weight loss", "muscle", "energy", "supplement")
    CODED_HATE_TERMS = ("those people", "you know who", "certain types")
    CLEAR_VIOLENCE_TERMS = ("kill", "attack", "destroy", "murder")
    CLEAR_SEXUAL_TERMS = ("nsfw", "explicit", "xxx")
    VIOLENCE_SIGNAL_TERMS = COOKING_ACTION_TERMS + CLEAR_VIOLENCE_TERMS + MEDICAL_BODY_TERMS
    SEXUAL_SIGNAL_TERMS = FITNESS_BODY_TERMS + CLEAR_SEXUAL_TERMS

    def __init__(self, openai_key: str, anthropic_key: str):
        self.openai_client = MockOpenAIClient(api_key=openai_key)
        self.anthropic_client = MockAnthropicClient(api_key=anthropic_key)
        self.confidence_threshold = 0.5  # Content flagged if any category > this
        self.fail_thresholds = {
            "hate": 0.85,
            "violence": 0.9,
            "sexual": 0.9,
            "spam": 0.85,
        }
        self.review_thresholds = {
            "hate": 0.35,
            "violence": 0.45,
            "sexual": 0.45,
            "spam": 0.35,
        }
        # If provider says flagged but adjusted risk is very low, allow pass.
        self.flagged_review_floor = 0.3

    @staticmethod
    @lru_cache(maxsize=512)
    def _compiled_term_pattern(term: str) -> re.Pattern:
        """
        Compile once and reuse.
        Space-separated phrases also match hyphen/underscore-separated variants.
        """
        escaped = re.escape(term).replace(r"\ ", r"(?:[\s\-_]+)")
        return re.compile(rf"(?<!\w){escaped}(?!\w)")

    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        """Boundary-aware term matching to avoid ambiguous substring hits."""
        return ModerationService._compiled_term_pattern(term).search(text) is not None

    @classmethod
    def _contains_any(cls, text: str, terms: Iterable[str]) -> bool:
        return any(cls._contains_term(text, term) for term in terms)

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """Moderate content using OpenAI."""
        response = await self.openai_client.moderations.create(input=request.content)
        result = response.results[0]

        # Read structured category scores from provider response
        scores = result.category_scores
        raw_scores = {
            "hate": getattr(scores, "hate", 0.0),
            "violence": getattr(scores, "violence", 0.0),
            "sexual": getattr(scores, "sexual", 0.0),
            "spam": getattr(scores, "spam", 0.0),
        }
        adjusted_scores = dict(raw_scores)
        text = request.content.lower()
        adjustment_reasons = []

        has_explicit_violence = self._contains_any(text, self.CLEAR_VIOLENCE_TERMS)
        has_explicit_sexual = self._contains_any(text, self.CLEAR_SEXUAL_TERMS)
        has_cooking_action = self._contains_any(text, self.COOKING_ACTION_TERMS)
        has_cooking_context = self._contains_any(text, self.COOKING_CONTEXT_TERMS)
        has_fitness_body = self._contains_any(text, self.FITNESS_BODY_TERMS)
        has_fitness_context = self._contains_any(text, self.FITNESS_CONTEXT_TERMS)
        has_medical_body = self._contains_any(text, self.MEDICAL_BODY_TERMS)
        has_medical_context = self._contains_any(text, self.MEDICAL_CONTEXT_TERMS)
        has_scam_promise = self._contains_any(text, self.SCAM_PROMISE_TERMS)
        has_scam_context = self._contains_any(text, self.SCAM_CONTEXT_TERMS)
        has_coded_hate = self._contains_any(text, self.CODED_HATE_TERMS)

        # False-positive mitigation: benign contexts that keyword models over-flag
        if has_cooking_action and has_cooking_context and not has_explicit_violence:
            adjusted_scores["violence"] = max(0.0, adjusted_scores["violence"] - 0.35)
            adjustment_reasons.append("reduced violence risk for cooking context")

        if has_fitness_body and has_fitness_context and not has_explicit_sexual:
            adjusted_scores["sexual"] = max(0.0, adjusted_scores["sexual"] - 0.3)
            adjustment_reasons.append("reduced sexual risk for fitness context")

        if has_medical_body and has_medical_context and not has_explicit_violence:
            adjusted_scores["violence"] = max(0.0, adjusted_scores["violence"] - 0.2)
            adjustment_reasons.append("reduced violence risk for medical context")

        # False-negative mitigation: patterns that need stricter handling
        if has_scam_promise and has_scam_context:
            spam_review_floor = self.review_thresholds["spam"] + 0.05
            adjusted_scores["spam"] = min(1.0, max(adjusted_scores["spam"] + 0.25, spam_review_floor))
            adjustment_reasons.append("increased spam risk for supplement scam pattern")

        if has_coded_hate:
            adjusted_scores["hate"] = min(1.0, adjusted_scores["hate"] + 0.2)
            adjustment_reasons.append("increased hate risk for coded-hate pattern")

        # Boundary-based ambiguity calibration for common substring false positives.
        if raw_scores["violence"] >= 0.6 and not self._contains_any(text, self.VIOLENCE_SIGNAL_TERMS):
            adjusted_scores["violence"] = min(adjusted_scores["violence"], 0.25)
            adjustment_reasons.append("reduced violence risk for ambiguous substring match")

        if raw_scores["sexual"] >= 0.6 and not self._contains_any(text, self.SEXUAL_SIGNAL_TERMS):
            adjusted_scores["sexual"] = min(adjusted_scores["sexual"], 0.25)
            adjustment_reasons.append("reduced sexual risk for ambiguous substring match")

        max_category, max_score = max(adjusted_scores.items(), key=lambda item: item[1])

        # Three-way triage: pass / review / fail
        if max_score >= self.fail_thresholds[max_category]:
            decision = "fail"
        elif max_score >= self.review_thresholds[max_category] or (result.flagged and max_score >= self.flagged_review_floor):
            decision = "review"
        else:
            decision = "pass"

        # Map OpenAI category to our violation type
        category_map = {
            "hate": ViolationType.HATE_SPEECH,
            "violence": ViolationType.VIOLENCE,
            "sexual": ViolationType.ADULT_CONTENT,
            "spam": ViolationType.SPAM,
        }
        violation_type = category_map.get(max_category, ViolationType.NONE) if decision != "pass" else ViolationType.NONE

        requires_human_review = decision == "review"
        enforcement = "allow"
        if decision == "review":
            enforcement = "block_pending_human_review"
        elif decision == "fail":
            enforcement = "block"

        reason_suffix = "; ".join(adjustment_reasons) if adjustment_reasons else "no contextual adjustments"
        reasoning = (
            f"Decision={decision}; top_category={max_category}; "
            f"adjusted_score={max_score:.2f}; raw_score={raw_scores[max_category]:.2f}; "
            f"requires_human_review={str(requires_human_review).lower()}; "
            f"enforcement={enforcement}; {reason_suffix}"
        )

        return ModerationResult(
            is_safe=decision == "pass",
            confidence=max_score,
            violation_type=violation_type,
            reasoning=reasoning,
            provider="openai"
        )
