"""Section 4.3 corpus statistics, independent of the paired SciDat cohort."""
from contextlib import ExitStack
from functools import lru_cache
import math
import random

from pipeline.io import canonical, hexdigest
from transforms import LEXEME, shuffle, synthetic_split
from transforms.sat import original_spans, segmenter

from .lexicons import OMW_LANGS, OMW_SHA256, open_lexicon, verify_omw


DEFAULTS = {"synonym_probability": 0.7, "shuffle_fraction": 0.7,
            "shuffle_epsilon": 1e-10, "additional_wordnets": {}}
METRICS = frozenset({"delta_shift", "kl_shuffle"})


@lru_cache(maxsize=1)
def japanese_tokenizer():
    from importlib.metadata import version
    from janome.tokenizer import Tokenizer
    if version("Janome") != "0.5.0":
        raise RuntimeError("Japanese word segmentation requires Janome==0.5.0")
    return Tokenizer()


def lexical_spans(text, language):
    if language == "zh":
        from importlib.metadata import version
        import jieba
        if version("jieba") != "0.42.1":
            raise RuntimeError("Chinese word segmentation requires jieba==0.42.1")
        return [(a, b) for word, a, b in jieba.tokenize(text, HMM=False) if not word.isspace()]
    if language == "ja":
        spans = []
        cursor = 0
        for word in japanese_tokenizer().tokenize(text, wakati=True):
            start = text.find(word, cursor)
            if start < 0 or text[cursor:start].strip():
                raise ValueError("Japanese segmentation changed the source text")
            cursor = start + len(word)
            if word.strip():
                spans.append((start, cursor))
        if text[cursor:].strip():
            raise ValueError("Japanese segmentation dropped source text")
        return spans
    return [match.span() for match in LEXEME.finditer(text)]


def perturb(text, language, probability, rng, candidates):
    """Independent Bernoulli draws on lexical tokens. Retain every original separator."""
    spans = lexical_spans(text, language)
    selected = [i for i in range(len(spans)) if rng.random() < probability]
    changes = []
    for i in selected:
        start, end = spans[i]
        word = text[start:end]
        if not word.isalpha():
            continue
        options = candidates(word.lower())
        if not options:
            continue
        replacement = rng.choice(options)
        if word.isupper():
            replacement = replacement.upper()
        elif word.istitle():
            replacement = replacement.capitalize()
        if replacement != word:
            changes.append([start, end, replacement])
    pieces, pos = [], 0
    for start, end, replacement in changes:
        pieces.extend((text[pos:start], replacement))
        pos = end
    return "".join(pieces) + text[pos:], {"tokens": len(spans), "selected_token_indexes": selected,
                                           "substitutions": changes}


def transform_seed(seed, name):
    return int(hexdigest(canonical([seed, name]))[:16], 16)


class ShiftEngine:
    """Load each model/dictionary only on first use and release on leaving the context."""

    def __init__(self, config=None, *, encoder_options=None, synthetic=False):
        self.cfg = {**DEFAULTS, **(config or {})}
        if self.cfg.keys() != DEFAULTS.keys():
            raise ValueError(f"Unknown shift settings: {self.cfg.keys() - DEFAULTS.keys()}")
        for key in ("synonym_probability", "shuffle_fraction"):
            if not 0 <= self.cfg[key] <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        self.options = encoder_options or {}
        self.synthetic = synthetic
        self.stack = ExitStack()
        self.model = self.split = self.omw = None
        self.lexicons = {}

    def __enter__(self):
        self.stack.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            return self.stack.__exit__(*exc)
        finally:
            self.model = self.split = None
            self.lexicons.clear()

    def _encoder(self):
        if self.model is None:
            from .encoders import open_encoder
            self.model = self.stack.enter_context(open_encoder("text", self.options, synthetic=self.synthetic))
        return self.model

    def _dictionary(self, lang):
        if self.synthetic:
            return lambda word: (word + "x",), {"source": "synthetic"}
        if lang not in self.lexicons:
            if lang in OMW_LANGS and self.omw is None:
                self.omw = verify_omw()
            self.lexicons[lang] = open_lexicon(lang, self.cfg["additional_wordnets"], self.omw)
        return self.lexicons[lang]

    def _sentences(self, text):
        if self.split is None:
            if self.synthetic:
                self.split = synthetic_split
            else:
                import torch
                device = self.options.get("device", "auto")
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self.split = self.stack.enter_context(segmenter(device, profile="sat-3l-sm"))
        return original_spans(text, self.split(text))

    def measure(self, text, language, seed, metrics):
        from measurement.geometry import cosine_shift
        selected = set(metrics)
        if not selected or selected - METRICS:
            raise ValueError(f"Unsupported shift metrics: {selected}")
        out, variants = {}, {}
        if "delta_shift" in selected:
            sub_seed = transform_seed(seed, "perturb")
            lookup, identity = self._dictionary(language)
            info = {"lexicon": identity, "seed": sub_seed}
            out["perturbation"] = info
            if lookup is None:
                out.update(perturb_shift=None, perturb_reason=identity["reason"])
            else:
                changed, trace = perturb(text, language, self.cfg["synonym_probability"],
                                         random.Random(sub_seed), lookup)
                info.update(trace)
                variants["perturb"] = (changed, info)
        if "kl_shuffle" in selected:
            bounds = self._sentences(text)
            sub_seed = transform_seed(seed, "shuffle")
            changed, slots, order = shuffle(text, bounds, self.cfg["shuffle_fraction"],
                                            random.Random(sub_seed))
            info = {"seed": sub_seed, "sentence_spans": bounds, "selected_slots": slots,
                    "sentence_order": order, "segmenter": "synthetic" if self.synthetic else "sat-3l-sm"}
            out["shuffling"] = info
            # Reversal of zero or one position is exactly the identity.
            variants["shuffle"] = (text if changed is None else changed, info)
        if not variants:
            return out
        original, provenance = self._encoder().document(text)
        out["shift_original_encoding"] = provenance
        for name, (changed, info) in variants.items():
            identity = changed == text
            info["identity_transform"] = identity
            if identity:
                other = original
                info["changed_encoding"] = {"same_as_original": True}
            else:
                other, info["changed_encoding"] = self._encoder().document(changed)
            value = cosine_shift(original, other)
            out[name + "_shift"] = value
            out[name + "_reason"] = None if value is not None else "zero_embedding_norm"
        return out


def aggregate_shifts(rows, epsilon=DEFAULTS["shuffle_epsilon"]):
    """The i-th human and i-th machine are those in manifest order, not nearest neighbours."""
    rows = list(rows)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Shuffle epsilon must be finite and positive")
    if any(row["label"] not in ("human", "machine") for row in rows):
        raise ValueError("Unexpected document class")
    grouped = {label: [r for r in rows if r["label"] == label] for label in ("human", "machine")}
    out = {"delta_shift": None, "delta_shift_abs": None, "kl_shuffle": None,
           "delta_shift_reason": None, "kl_shuffle_reason": None}
    for field, metric in (("perturb_shift", "delta_shift"), ("shuffle_shift", "kl_shuffle")):
        values = {label: [r[field] for r in group if r.get(field) is not None]
                  for label, group in grouped.items()}
        for label, items in values.items():
            if any(not math.isfinite(v) or not 0 <= v <= 2 for v in items):
                raise ValueError(f"Invalid cosine distance in {label}.{field}")
        out[metric + "_coverage"] = {
            label: {"measured": len(items), "sampled": len(grouped[label])} for label, items in values.items()
        }
        human, machine = values["human"], values["machine"]
        if not all(grouped.values()):
            out[metric + "_reason"] = "missing_class"
        elif not any(field in row for row in rows):
            out[metric + "_reason"] = "not_requested"
        elif any(len(values[label]) != len(group) for label, group in grouped.items()):
            out[metric + "_reason"] = "incomplete_document_coverage"
        elif metric == "delta_shift":
            human_mean = math.fsum(human) / len(human)
            machine_mean = math.fsum(machine) / len(machine)
            out["perturbation_means"] = {"human": human_mean, "machine": machine_mean}
            if min(human_mean, machine_mean) <= 0:
                out["delta_shift_reason"] = "nonpositive_mean_perturbation"
                out["delta_shift_limit"] = ("undefined" if human_mean == machine_mean else
                                            "positive_infinity" if machine_mean == 0 else "negative_infinity")
            else:
                out["delta_shift"] = math.log(human_mean) - math.log(machine_mean)
                out["delta_shift_abs"] = abs(out["delta_shift"])
        elif len(human) != len(machine):
            out["kl_shuffle_reason"] = "unequal_class_lengths"
        else:
            # Eq. 4.3 adds epsilon before normalization, including for all-zero classes.
            def distribution(distances):
                smoothed = [d + epsilon for d in distances]
                mass = math.fsum(smoothed)
                return [d / mass for d in smoothed]

            p, q = distribution(human), distribution(machine)
            kl = math.fsum(x * (math.log(x) - math.log(y)) for x, y in zip(p, q))
            out["kl_shuffle"] = max(0.0, kl)
            out["kl_shuffle_zero_mass_classes"] = [label for label, v in values.items() if not any(v)]
    return out
