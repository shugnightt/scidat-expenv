import copy
import unittest
from unittest.mock import Mock

from generation.screening import (SUMMARY_BLOCKS_INVALID, SUMMARY_TOO_LONG,
                                  summary_length_screening)
from research_protocol.replay_quality import reason


SOURCE = {"source_id": "test", "lang": "ru", "text": "абвгд ежзи"}


def reply(raw, finish="stop"):
    status = {"stop": "complete", "length": "incomplete"}.get(finish, "unknown")
    return {"raw": raw, "normalized": " ".join(raw.split()),
            "meta": {"finish_reason": finish, "status": status}}


class ReplayQualityTest(unittest.TestCase):
    def test_completion_precedes_content(self):
        screen = Mock(side_effect=AssertionError("Unexpected call"))
        for stage in ("summary", "article", "opening", "continuation"):
            for raw, finish, suffix in (("## Title", "length", "length_limit_partial"),
                                        ("\n ", "length", "length_limit_no_text"),
                                        ("OK", None, "not_complete"),
                                        ("OK", "other", "not_complete")):
                with self.subTest(stage=stage, finish=finish):
                    self.assertEqual(reason(stage, reply(raw, finish), SOURCE, screen),
                                     stage + "_" + suffix)
            self.assertEqual(reason(stage, reply(" \t\n"), SOURCE, None), stage + "_empty")

    def test_historical_screen_is_authoritative(self):
        for raw, expected in (("Содержание: абвгд Профиль: очень длинный", None),
                              ("Content: abcde Profile: **long** profile", None),
                              ("Content: abcdef Profile: x", SUMMARY_TOO_LONG),
                              ("raw", SUMMARY_BLOCKS_INVALID),
                              ("Профиль: x Содержание: y", SUMMARY_BLOCKS_INVALID)):
            with self.subTest(raw=raw):
                self.assertEqual(reason("summary", reply(raw), SOURCE, summary_length_screening),
                                 expected)
        custom = Mock(return_value={"reason": "registered_summary_failure"})
        self.assertEqual(reason("summary", reply(" a\n b "), SOURCE, custom),
                         "registered_summary_failure")
        custom.assert_called_once_with(SOURCE["text"], "a b")

    def test_nonstandard_intermediate_has_no_article_constraints(self):
        self.assertIsNone(reason("summary", reply("## Notes\n**Содержание:** не по шаблону"),
                                 SOURCE, None))
        self.assertIsNone(reason("article", reply("A."), SOURCE, Mock(side_effect=AssertionError)))

    def test_delivery_on_all_writer_stages(self):
        for raw, tag in (
            ("# Введение", "markdown_heading"),
            ("Введение.\n  ## Методы", "markdown_heading"),
            ("First section. ### Findings", "markdown_heading"),
            ("Main **result** follows.", "markdown_bold"),
            ("**Выводы.** Далее", "markdown_bold"),
            ("~~~text\r\nResults\r\n~~~", "markdown_fence"),
            ("\x60\x60\x60python\nprint(1)\n\x60\x60\x60", "markdown_fence"),
            ("| A | B |\n| :--- | ---: |\n| 1 | 2 |", "markdown_table"),
            ("Часть первая\n---\nЧасть вторая", "markdown_rule"),
            ("Конечно! Вот готовый текст:\nНачало.", "chat_wrapper"),
            ("Sure, here's the requested article:\nFirst.", "chat_wrapper"),
            ("Ниже приведён подготовленный текст.", "chat_wrapper"),
            ("Я не могу выполнить ваш запрос без документа.", "chat_wrapper"),
            ("I'm sorry, but I cannot complete this assignment.", "chat_wrapper"),
        ):
            for stage in ("article", "opening", "continuation"):
                with self.subTest(stage=stage, raw=raw):
                    record = reply(raw)
                    original = copy.deepcopy(record)
                    self.assertEqual(reason(stage, record, SOURCE, None), stage + "_" + tag)
                    self.assertEqual(record, original)

    def test_keep_notation_and_substantive_text(self):
        for text in ("C# и F# используют типы. Образец #23. [1–3].",
                     "x**2 + y**2 = z**2, 2 ** n ** 2, p < 0.01**.",
                     "P(A|B) = |A∩B| / |B|. *** p < 0.001.",
                     "Источник [12](https://example.org/a#part) и https://example.net.",
                     "Конечно, оценка имеет ограничения.",
                     "Here is the first example. Below is the equation.",
                     "I cannot establish whether the sample is representative.",
                     "Мы не можем выполнить задание без обучения испытуемых.",
                     "Введение\n1. Задачи\n2. Условия", "x", "Вот почему это важно."):
            with self.subTest(text=text):
                self.assertIsNone(reason("article", reply(text), SOURCE, None))

    def test_invalid_records_are_not_retries(self):
        with self.assertRaises(ValueError):
            reason("unknown", reply("A"), SOURCE, None)
        record = reply("## Heading")
        record["normalized"] = "Heading"
        with self.assertRaises(ValueError):
            reason("article", record, SOURCE, None)
        with self.assertRaises(RuntimeError):
            reason("summary", reply("A"), SOURCE, Mock(side_effect=RuntimeError))


if __name__ == "__main__":
    unittest.main()
