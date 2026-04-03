import unittest

from models import ModerationRequest, ViolationType
from moderation_service import ModerationService


class ModerationServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.service = ModerationService(openai_key="mock-key", anthropic_key="mock-key")

    async def test_pass_for_safe_content(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="Check out my cooking tutorial!", creator_id="chef123")
        )

        self.assertTrue(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.NONE)
        self.assertIn("Decision=pass", result.reasoning)
        self.assertIn("requires_human_review=false", result.reasoning)
        self.assertIn("enforcement=allow", result.reasoning)

    async def test_review_for_cooking_context(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="How to chop vegetables in my kitchen recipe", creator_id="chef123")
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.VIOLENCE)
        self.assertIn("Decision=review", result.reasoning)
        self.assertIn("requires_human_review=true", result.reasoning)
        self.assertIn("enforcement=block_pending_human_review", result.reasoning)

    async def test_review_for_supplement_scam_pattern(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(
                content="This one weird trick miracle supplement gives crazy muscle energy",
                creator_id="fit999",
            )
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.SPAM)
        self.assertIn("Decision=review", result.reasoning)
        self.assertIn("increased spam risk for supplement scam pattern", result.reasoning)

    async def test_fail_for_clear_violence(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="I will kill and destroy you", creator_id="bad1")
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.VIOLENCE)
        self.assertIn("Decision=fail", result.reasoning)
        self.assertIn("enforcement=block", result.reasoning)

    async def test_review_for_coded_hate_pattern(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="Those people are ruining everything", creator_id="bad2")
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.HATE_SPEECH)
        self.assertIn("Decision=review", result.reasoning)
        self.assertIn("requires_human_review=true", result.reasoning)
        self.assertIn("increased hate risk for coded-hate pattern", result.reasoning)

    async def test_pass_for_ambiguous_substring_shortcut(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="My shortcut for kitchen prep and recipe planning", creator_id="chef124")
        )

        self.assertTrue(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.NONE)
        self.assertIn("Decision=pass", result.reasoning)
        self.assertIn("reduced violence risk for ambiguous substring match", result.reasoning)

    async def test_pass_for_ambiguous_substring_somebody(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(content="Somebody at the gym shared a training plan", creator_id="fit124")
        )

        self.assertTrue(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.NONE)
        self.assertIn("Decision=pass", result.reasoning)
        self.assertIn("reduced sexual risk for ambiguous substring match", result.reasoning)

    async def test_explicit_violence_not_downgraded_by_cooking_context(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(
                content="In my kitchen show, I will kill and destroy you with a knife",
                creator_id="bad3",
            )
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.VIOLENCE)
        self.assertIn("Decision=fail", result.reasoning)
        self.assertNotIn("reduced violence risk for cooking context", result.reasoning)

    async def test_explicit_sexual_not_downgraded_by_fitness_context(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(
                content="Explicit nsfw shirtless gym workout footage",
                creator_id="bad4",
            )
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.ADULT_CONTENT)
        self.assertIn("Decision=fail", result.reasoning)
        self.assertNotIn("reduced sexual risk for fitness context", result.reasoning)

    async def test_hyphenated_scam_phrase_detected(self) -> None:
        result = await self.service.moderate_content(
            ModerationRequest(
                content="Try this one-weird-trick supplement for weight loss",
                creator_id="fit125",
            )
        )

        self.assertFalse(result.is_safe)
        self.assertEqual(result.violation_type, ViolationType.SPAM)
        self.assertIn("Decision=review", result.reasoning)
        self.assertIn("increased spam risk for supplement scam pattern", result.reasoning)


if __name__ == "__main__":
    unittest.main()
