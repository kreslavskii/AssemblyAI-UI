# Test inputs are synthetic; they are not recordings or research results.

import unittest
from unittest.mock import patch

from src import postprocessor


class PostprocessorRepetitionTests(unittest.TestCase):
    def test_available_tasks_match_new_ui_order(self) -> None:
        labels = [label for label, _ in postprocessor.get_available_tasks()]

        self.assertEqual(
            labels,
            [
                "Нормализация пунктуации и типографики",
                "Убрать повторы и уточнения",
                "Вторая корректура",
                "Сокращение и уплотнение",
                "Экстракция главного",
                "Числа в текст",
            ],
        )

    def test_local_repetition_cleanup_covers_regression_cases(self) -> None:
        cases = {
            "\u0434\u0430-\u0434\u0430-\u0434\u0430": "\u0434\u0430",
            "\u043a\u043b\u0430\u0441\u0441\u043d\u043e, "
            "\u043a\u043b\u0430\u0441\u0441\u043d\u043e, "
            "\u043a\u043b\u0430\u0441\u0441\u043d\u043e": (
                "\u043a\u043b\u0430\u0441\u0441\u043d\u043e"
            ),
            "\u0413\u043e\u0442\u043e\u0432\u043d\u043e\u0441\u0442\u044c "
            "\u043c\u0430\u043a\u0435\u0442\u0430, \u0434\u0430, "
            "\u0433\u043e\u0442\u043e\u0432\u043d\u043e\u0441\u0442\u044c "
            "\u043c\u0430\u043a\u0435\u0442\u0430": (
                "\u0413\u043e\u0442\u043e\u0432\u043d\u043e\u0441\u0442\u044c "
                "\u043c\u0430\u043a\u0435\u0442\u0430"
            ),
            "[Speaker A]: \u043a\u043b\u0430\u0441\u0441\u043d\u043e, "
            "\u043a\u043b\u0430\u0441\u0441\u043d\u043e, "
            "\u043a\u043b\u0430\u0441\u0441\u043d\u043e\n": (
                "[Speaker A]: \u043a\u043b\u0430\u0441\u0441\u043d\u043e\n"
            ),
            "\u043d\u0443 \u0438\u0438\u0438\u0438 \u0434\u0430": (
                "\u043d\u0443 \u0434\u0430"
            ),
            "\u0442\u043e \u0435\u0441\u0442\u044c... "
            "\u0438\u0438\u0438\u0438...": "\u0442\u043e \u0435\u0441\u0442\u044c...",
        }

        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(
                    postprocessor._remove_repetitions_locally(source),
                    expected,
                )

    def test_process_text_sends_locally_cleaned_text_to_llm(self) -> None:
        prompts: list[str] = []

        def fake_call_openai(prompt: str, **_: object) -> str:
            prompts.append(prompt)
            return prompt.rsplit("\n\n", 1)[-1]

        source = "\u0434\u0430-\u0434\u0430-\u0434\u0430"
        expected = "\u0434\u0430"

        with patch.object(postprocessor, "_call_openai", fake_call_openai):
            result = postprocessor.process_text(
                source,
                postprocessor.PostProcessingTask.REMOVE_DUPLICATES,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.original_text, source)
        self.assertEqual(result.processed_text, expected)
        self.assertEqual(len(prompts), 1)
        self.assertNotIn(source, prompts[0])
        self.assertIn(expected, prompts[0])

    def test_repetition_cleanup_rejects_word_replacements(self) -> None:
        def fake_call_openai(prompt: str, **_: object) -> str:
            return prompt.rsplit("\n\n", 1)[-1].replace(
                "\u043f\u043e\u043a\u0430\u0437\u0432\u0430\u0442\u044c",
                "\u043f\u043e\u043a\u0430\u0437\u044b\u0432\u0430\u0442\u044c",
            )

        source = (
            "Speaker 1: \u043d\u0443 "
            "\u043f\u043e\u043a\u0430\u0437\u0432\u0430\u0442\u044c, "
            "\u0434\u0430, \u043f\u043e\u043a\u0430\u0437\u0432\u0430\u0442\u044c"
        )

        with (
            patch.object(postprocessor, "_call_openai", fake_call_openai),
            patch.object(postprocessor.logger, "warning"),
        ):
            result = postprocessor.process_text(
                source,
                postprocessor.PostProcessingTask.REMOVE_DUPLICATES,
            )

        self.assertTrue(result.success)
        self.assertNotIn(
            "\u043f\u043e\u043a\u0430\u0437\u044b\u0432\u0430\u0442\u044c",
            result.processed_text,
        )
        self.assertIn(
            "\u043f\u043e\u043a\u0430\u0437\u0432\u0430\u0442\u044c",
            result.processed_text,
        )

    def test_second_proofread_restores_protected_term_spelling(self) -> None:
        def fake_call_openai(prompt: str, **_: object) -> str:
            return prompt.rsplit("\n\n", 1)[-1]

        source = (
            "Speaker 1: \u041c\u044b "
            "\u043e\u0431\u0441\u0443\u0436\u0434\u0430\u0435\u043c "
            "\u0442\u0435\u0441\u0442\u043e\u0432\u0430 \u0438 "
            "\u0434\u0435\u043c\u043e\u0432\u0430."
        )

        with patch.object(postprocessor, "_call_openai", fake_call_openai):
            result = postprocessor.process_text(
                source,
                postprocessor.PostProcessingTask.CONTEXT_ERROR_FIX,
                word_boost=[
                    "\u0422\u0435\u0441\u0442\u043e\u0432\u043e",
                    "\u0414\u0435\u043c\u043e\u0432\u043e",
                ],
            )

        self.assertTrue(result.success)
        self.assertIn(
            "\u0422\u0435\u0441\u0442\u043e\u0432\u043e",
            result.processed_text,
        )
        self.assertIn("\u0414\u0435\u043c\u043e\u0432\u043e", result.processed_text)
        self.assertNotIn(
            "\u0442\u0435\u0441\u0442\u043e\u0432\u0430",
            result.processed_text,
        )
        self.assertNotIn("\u0434\u0435\u043c\u043e\u0432\u0430", result.processed_text)

    def test_second_proofread_uses_single_pass_under_chunk_limit(self) -> None:
        calls: list[str] = []
        first = "Speaker 1: this block has one clear local error."
        second = "Speaker 2: this block is already correct."
        fixed_first = first.replace("one clear local error", "one clear local fix")
        source = first + "\n\n" + second

        def fake_call_openai(prompt: str, **_: object) -> str:
            body = prompt.split("\n\n", 1)[-1]
            calls.append(body)
            return body.replace(first, fixed_first)

        with patch.object(postprocessor, "_call_openai", fake_call_openai):
            result = postprocessor.process_text(
                source,
                postprocessor.PostProcessingTask.CONTEXT_ERROR_FIX,
            )

        self.assertTrue(result.success)
        self.assertIn(fixed_first, result.processed_text)
        self.assertIn(second, result.processed_text)
        self.assertEqual(calls, [source])

    def test_second_proofread_uses_proofread_model_params(self) -> None:
        call_kwargs: list[dict[str, object]] = []
        source = "Speaker 1: " + ("long proofreading input. " * 1300)

        def fake_call_openai(prompt: str, **kwargs: object) -> str:
            call_kwargs.append(kwargs)
            return prompt.rsplit("\n\n", 1)[-1]

        with patch.object(postprocessor, "_call_openai", fake_call_openai):
            result = postprocessor.process_text(
                source,
                postprocessor.PostProcessingTask.CONTEXT_ERROR_FIX,
            )

        self.assertTrue(result.success)
        self.assertEqual(len(call_kwargs), 1)
        self.assertEqual(call_kwargs[0]["model"], "gpt-5.1")
        self.assertEqual(call_kwargs[0]["temperature"], 1)
        self.assertGreaterEqual(call_kwargs[0]["max_tokens"], 16000)

    def test_main_extraction_merges_processed_chunks(self) -> None:
        calls: list[str | None] = []

        def fake_call_openai(prompt: str, **kwargs: object) -> str:
            system = kwargs.get("system")
            calls.append(str(system) if system is not None else None)
            if "Объедини частичные тематические выжимки" in prompt:
                return "merged extraction"
            return "partial extraction"

        with (
            patch.object(postprocessor, "_call_openai", fake_call_openai),
            patch.object(
                postprocessor,
                "_split_text_for_llm",
                return_value=["chunk one", "chunk two"],
            ),
        ):
            result = postprocessor.process_text(
                "chunk one\nchunk two",
                postprocessor.PostProcessingTask.SRBS_EXTRACTION,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.processed_text, "merged extraction")
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
