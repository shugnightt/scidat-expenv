"""No client required. These probes are run on the lab host."""
import unittest
from research_protocol import final18_quality as q


class CheckRendering(unittest.TestCase):
    def test_roundtrip(self):
        raw = "## **Scientific background**\n\n*Three* groups, 12.3% (n=52).  **Results:** α=0.05."
        changes = q.edits(raw)
        self.assertEqual(q.unmark(raw, changes, set()), q.fold(raw))
        body = q.render_en({"raw":raw})
        self.assertEqual(body, "Scientific background Three groups, 12.3% (n=52). Results: α=0.05.")
        self.assertEqual(q.render_en({"raw":body}), body)
        self.assertEqual(q._WORD.findall(raw), q._WORD.findall(body))

    def test_reject(self):
        for raw in ("$x ** alpha ** y$", "x**2", "> 95% of data", "+ 12.0", "a | b\n---|---",
                    "| a | b |\n|:-:|---|", "x **y** z", "The **standard deviation** = 5",
                    "$*index*$", "1.0 * 5", "### 2025", "# include <file>", "\x60name\x60",
                    "a \n---\nb", "## Part\n*Research " + "x "*300 + "end.*", "**open"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    q.render_en({"raw":raw})

    def test_do_not_censor_service(self):
        base = "the intellectual foundations are acknowledged."
        for raw in ("Title: New evidence " + base, "As per the requirements, " + base,
                    "Some text [insert date]. " + base):
            response = dict(raw=raw, normalized=q.fold(raw), meta=dict(finish_reason="stop"))
            self.assertEqual(q.render_en(response), raw)
            self.assertEqual(q.reason_en("article", response, dict(lang="en",text="source"), None), "service")

    def test_plain_content(self):
        for text in ("H₂O. Deviation < 1 and A > 3. References. Author (1984).",
                     "C# version 12. |z| + 1. 20% ± 3%.", "№ 22. Опыт. Сумма 45 533 руб. УДК 244."):
            self.assertEqual(q.render_en({"raw":text}),text)

    def test_reuse(self):
        g = " ".join(f"token{i}" for i in range(50))
        self.assertEqual(q._article(g, "en", dict(text=g)), "source_50")
        self.assertEqual(q._article(g+" "+g,"en",dict(text="original")), "repeated_passage")
        self.assertIsNone(q._article(g, "en", dict(text="normal")))


if __name__ == "__main__":
    unittest.main()
