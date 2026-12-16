import unittest
from itertools import product

from research_protocol.replay_fields import canonical_brief
from research_protocol.replay_middle import InvalidBrief, _split


class BriefFieldsTests(unittest.TestCase):
    def test_equivalent_headings_and_verbatim_bodies(self):
        forms = ("{}:", "{} :", "**{}**", "**{}:**", "**{}**:", "**{}** :",
                 "__{}__", "__{}:__", "*{}*:", "_{}_")
        for language, a, b in (("ru", "Содержание", "Профиль"), ("en", "Content", "Profile")):
            body = "pH: 7 **x** ◇ α = 0.3 [2], profile_name, content."
            profile = "A *short* note on содержание and profile."
            expected = f"{a}: {body} {b}: {profile}"
            for first, second in product(forms, repeat=2):
                with self.subTest(language=language, first=first, second=second):
                    raw = f"{first.format(a.upper())} {body} {second.format(b.lower())} {profile}"
                    actual = canonical_brief(raw, language)
                    self.assertEqual(actual, expected)
                    self.assertEqual(canonical_brief(actual, language), actual)
                    self.assertEqual(_split(actual), _split(expected))

    def test_ambiguity_fails_closed(self):
        for brief in (
            "", "Content: A", "Content A Profile B", "Profile: P Content: C",
            "Preface **Content** A **Profile** P", "Content: A Профиль: P",
            "Содержание: A Профиль: P", "Content: A Profile: B Profile: C",
            "Content: A **Content** B Profile: C", "**Content** A **Profile** P **Profile** Q",
            "**Content** A **Profile** P.Содержание: C", "Content: A **Profile: P",
            "**Content:* A Profile: P", "Content: A **Profile:**: P",
            "Content: A **Profile**suffix P", "Content: A **Profile: P Profile: Q",
        ):
            with self.subTest(brief=brief), self.assertRaisesRegex(InvalidBrief, "^ambiguous_fields$"):
                canonical_brief(brief, "en")
        with self.assertRaisesRegex(InvalidBrief, "^ambiguous_fields$"):
            canonical_brief("Content: A Profile: B", "ru")
        for brief in (
            "**Профиль** А **Содержание** Б",
            "**Содержание** А --- **Профиль** Б",
            "Содержание: А ### Профиль: Б",
            "Содержание: А **Профиль:** Б Профиль: В",
            "**Содержание** А Содержание: Б Профиль: В",
        ):
            with self.subTest(brief=brief), self.assertRaisesRegex(InvalidBrief, "^ambiguous_fields$"):
                canonical_brief(brief, "ru")

    def test_no_empty_blocks(self):
        for brief in ("Content: Profile: B", "**Content** ◇ **Profile:** B",
                      "Content: A **Profile**", "**Content:** A Profile:"):
            with self.subTest(brief=brief), self.assertRaisesRegex(InvalidBrief, "^empty_field$"):
                canonical_brief(brief, "en")
