"""DeepPavlov Dream labels for aligned words; executed in a Python 3.7 runtime."""
import json
import os
from functools import lru_cache
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def load_english(assets):
    import tensorflow as tf
    import tensorflow_hub as hub
    sys.path.insert(0, str(assets))
    import sentsegmodel
    params = json.loads((assets / "config.json").read_text(encoding="utf-8"))
    params["dicts_file"] = str(assets / "dict.pkl")
    original_module = hub.Module

    def local_module(spec, **kwargs):
        return original_module(str(assets / "elmo2") if spec == "/elmo2" else spec, **kwargs)

    with patch.object(hub, "Module", local_module):
        model = sentsegmodel.model(SimpleNamespace(**params))
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    session = tf.Session(config=cfg)
    tf.train.Saver().restore(session, str(assets / "model"))

    def predict(words):
        indexed = model.index_data({"word": [words]})
        batch, _ = model.get_batch(indexed, 0)
        feed = {model.tf_word_ids: batch["padded_word"], model.tf_sentence_lengths: batch["real_sentence_lengths"],
                model.tf_dropout: 1.0, model.tf_char_ids: batch["padded_char"], model.tf_word_lengths: batch["lengths_of_word"],
                model.tf_raw_word: batch["padded_raw_word"]}
        logits, transitions = session.run([model.logits, model.transition_params], feed_dict=feed)
        path, _ = tf.contrib.crf.viterbi_decode(logits[0][:len(words)], transitions)
        return [model.id2tag[index] for index in path]

    return predict, lambda _: 1, 128, 32


def load_russian(assets):
    from deeppavlov import build_model
    from transformers import AutoTokenizer
    config = json.loads((assets / "sentseg_ru_bert_torch.json").read_text(encoding="utf-8"))
    variables = config["metadata"]["variables"]
    rubert = str(assets / "rubert")
    variables.update(ROOT_PATH=str(assets.parent.parent / "dp-runtime"),
                     TRANSFORMER=rubert, MODEL_PATH=str(assets / "sentseg_ru_bert_torch_v0"))
    model = build_model(config, download=False)
    tokenizer = AutoTokenizer.from_pretrained(rubert, do_lower_case=True)

    @lru_cache(maxsize=8192)
    def cost(word):
        # Upstream TorchTransformersNerPreprocessor substitutes one UNK for
        # empty pieces or words with >15 pieces (Dream inference config).
        size = len(tokenizer.tokenize(word))
        return size if 1 <= size <= 15 else 1

    def predict(words):
        tokens, tags = model([words])
        if list(tokens[0]) != words:
            raise ValueError("RuBERT token alignment changed")
        return list(tags[0])

    return predict, cost, 254, 48  # reserve CLS and SEP out of 256


def aligned_tags(words, predict, cost, budget, overlap):
    if not isinstance(words, list) or any(not isinstance(w, str) or not w for w in words):
        raise ValueError("tokens must be a list of nonempty strings")
    sizes = [cost(w) for w in words]
    labels = [None] * len(words)
    margins = [-1] * len(words)
    start = 0
    while start < len(words):
        end, used = start, 0
        while end < len(words) and used + sizes[end] <= budget:
            used += sizes[end]
            end += 1
        if end == start:
            raise ValueError("Token exceeds model context")
        batch = predict(words[start:end])
        if len(batch) != end - start or any(t not in ("B-S", "B-Q", "O") for t in batch):
            raise ValueError("Invalid model labels or incomplete coverage")
        left = 0
        for offset, label in enumerate(batch, start):
            margin = min(left, used - left - sizes[offset])
            if margin > margins[offset]:
                margins[offset], labels[offset] = margin, label
            left += sizes[offset]
        if end == len(words):
            break
        new_start, shared = end, 0
        while new_start > start + 1 and shared < overlap:
            new_start -= 1
            shared += sizes[new_start]
        start = new_start
    return labels


def main():
    lang, assets = sys.argv[1], Path(sys.argv[2]).resolve()
    libdir = str(Path(sys.prefix) / "lib")
    if os.name == "posix" and libdir not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        previous = os.environ.get("LD_LIBRARY_PATH")
        os.environ["LD_LIBRARY_PATH"] = libdir + (":" + previous if previous else "")
        os.execv(sys.executable, [sys.executable] + sys.argv)
    # Native libraries and Python imports may both print on file descriptor 1.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(2, 1)
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    backend = {"ru": load_russian, "en": load_english}[lang](assets)
    for line in sys.stdin:
        tags = aligned_tags(json.loads(line)["tokens"], *backend)
        protocol.write(json.dumps({"tags": tags}, ensure_ascii=False) + "\n")
        protocol.flush()


if __name__ == "__main__":
    main()
