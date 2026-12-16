from string import Formatter
import unittest

from generation.protocol import parameters
from pipeline.io import canonical, hexdigest
from research_protocol.replay_legacy import ARMS as LEGACY
from research_protocol.replay_recent import ALIASES, ARMS, LEGACY_DELIVERY, PLAIN


# SHA-256 of the historical summary/article objects only. Run labels, config,
# raw replies, role assignments and prompts from actual source texts are excluded.
HISTORICAL = {
    "v35b": "af924ce9da24b002307b1ccd6028e661183445c2043cd058f6dfa243ce183401",
    "v42": "099f3ccad1fc679e81d2f93902d4941d70926f7132986c90133a5b194846b1a2",
    "v39": "407af581339b0144ff09e3fa955b3b13366518f07247eb22838f35627a22abc4",
    "v40": "056a861a644e5b4cf37c55241fefabca9ed8e0a84d9a93eaa0d542365b1b03bd",
    "v41": "ba2608548658f7cd62d18e186552cb711f60cfd27d7fa8d6983cd3c5cf9341d5",
    "v43": "6d338986f6fc24ab456ffcff0f66b668be0e60d8b02a1c8a3098b34ef47dc12d",
    "v44": "0cbf1dc5a90e682e6b7fd2faaa7fa5b78a690dfaceb00a98d5ea3d854b48df61",
    "v45": "f7ce312f4b04d41794796d12446b3a68d25842ada6bb22844263a0a04bc4f48f",
    "v46": "d7ebf870ba9286c975216beea214c6e89714e772b6f91d7eb81e68b004c9970d",
    "v47": "89ddfa44ea7737562ec30f66fe128199c96cfe6177fb5fe5788f45c2d592fad7",
    "v52": "f10fc1d90183816d76f1c08bdf15a221fd6bc9266bda780b67d58dd63cf10a45",
}


class RecentReplay(unittest.TestCase):
    def test_historical_templates(self):
        for key, expected in HISTORICAL.items():
            saved = {k: v for k, v in ARMS[key].items() if k in ("summary", "article")}
            self.assertEqual(hexdigest(canonical(saved)), expected, key)
        for key in ("v37a", "t70", "t115", "p85"):
            for stage in ("summary", "article"):
                self.assertEqual(ARMS[key][stage], ARMS["v42"][stage])

    def test_versions_and_settings(self):
        self.assertEqual(len(ARMS), 18)
        self.assertTrue(ARMS.keys().isdisjoint(ALIASES))
        self.assertTrue(set(ALIASES.values()) <= set(ARMS))
        self.assertEqual(ALIASES["v34"], "v42")
        self.assertEqual(ALIASES["v36"], "v37a")
        self.assertEqual(ALIASES["v35"], "v35b")
        self.assertEqual(ALIASES["night14-p85-large-260-v1"], "p85")
        fingerprints = set()
        sampling = {"t70": {"temperature": 0.7}, "t115": {"temperature": 1.15}, "p85": {"top_p": 0.85}}
        for key, arm in ARMS.items():
            self.assertEqual(arm["kind"], "direct" if key == "v35b" else "summary")
            self.assertEqual("summary" in arm, key != "v35b")
            self.assertEqual(arm["first"], "low")
            self.assertEqual(arm["writer"], "max" if key == "v37a" else "low")
            self.assertTrue(arm["note"].isascii())
            params = {k: v for k, v in arm.items()
                      if k not in ("summary", "article", "kind", "first", "writer", "note")}
            self.assertEqual(params, sampling.get(key, {}))
            fingerprints.add(canonical({k: v for k, v in arm.items() if k != "note"}))
        self.assertEqual(len(fingerprints), len(ARMS))

    def test_rendered_messages(self):
        for key, arm in ARMS.items():
            for lang in ("ru", "en"):
                with self.subTest(key=key, lang=lang):
                    source = dict(lang=lang, text="Source {field} contents")
                    brief = "A new request {literal}" if key != "v35b" else None
                    for stage in ("summary", "article") if brief else ("article",):
                        self.assertEqual(set(arm[stage]), {"ru", "en"})
                        form = arm[stage][lang]
                        self.assertEqual(set(form), {"system", "text"})
                        self.assertIsInstance(form["system"], str)
                        args = parameters(source, brief if stage == "article" else None)
                        args["words"] = len(source["text"].split())
                        for _, name, spec, conv in Formatter().parse(form["text"]):
                            if name is not None:
                                self.assertIn(name, args)
                                self.assertFalse(spec or conv)
                        result = form["text"].format(**args)
                        self.assertEqual(result.count(args["text"]), 1)
                        if stage == "article":
                            delivery = (LEGACY_DELIVERY if key in ("v53", "v55") else PLAIN["delivery"])[lang]
                            self.assertEqual(result.count(delivery), 1)
                            if key == "v35b":
                                self.assertTrue(result.endswith(delivery + "\n\n---\n" + source["text"]))
                            else:
                                self.assertTrue(result.endswith(delivery))
                                self.assertNotIn(source["text"], result)
                            self.assertEqual("{words}" in form["text"], key not in ("v45", "v47", "v53", "v55"))

    def test_stage_cross_without_mutating_parents(self):
        old = LEGACY["v02"]
        for key in ("v53", "v54"):
            self.assertEqual(ARMS[key]["summary"], old["summary"])
        self.assertEqual(ARMS["v55"]["summary"], ARMS["v42"]["summary"])
        self.assertEqual(ARMS["v54"]["article"], ARMS["v42"]["article"])
        for key in ("v53", "v55"):
            for lang in ("ru", "en"):
                form = old["article"][lang]
                self.assertEqual(ARMS[key]["article"][lang],
                                 dict(form, text=form["text"] + "\n\n" + LEGACY_DELIVERY[lang]))


if __name__ == "__main__":
    unittest.main()
