"""Replay inventory. Different historical names need not mean different requests."""
from copy import deepcopy
from pathlib import Path
import re

from pipeline.io import read
from . import replay_early, replay_legacy, replay_middle, replay_topics
from . import replay_recent, replay_serial, replay_context


def version(key):
    if not re.fullmatch("[a-z][a-z0-9]{1,6}", key):
        raise ValueError("Bad replay key")
    return "replay16-" + key + "-80-v1"


def series():
    arms, aliases = {}, {}
    delivery = read(Path(__file__).with_name("delivery.json"))
    for module in (replay_legacy, replay_early, replay_middle, replay_topics):
        aliases.update(module.ALIASES)
        for key, arm in deepcopy(module.ARMS).items():
            for lang, form in arm["article"].items():
                body = form["text"]
                if module == replay_legacy:
                    extra = {"ru": "Не используйте разметку Markdown.",
                             "en": "Do not use Markdown formatting."}[lang]
                    form["text"] += "\n\n" + extra
                else:
                    # Keep the original instruction language and the final data boundary.
                    extra = delivery["ru" if re.search("[а-яА-Я]", body) else lang]
                    edge = "\n\n---\n{text}"
                    if edge in body:
                        form["text"] = body.replace(edge, "\n\n" + extra + edge)
                    else:
                        form["text"] += "\n\n" + extra
            arm["note"] += (" Add Markdown prohibition." if module == replay_legacy
                            else " Add plain-text delivery in instruction language.")
            arms[key] = arm
    for module in (replay_recent, replay_serial, replay_context):
        if set(arms) & set(module.ARMS):
            raise ValueError("Duplicate replay keys")
        arms.update(deepcopy(module.ARMS))
        aliases.update(getattr(module, "ALIASES", {}))
    for label, other in aliases.items():
        aliases[label] = aliases.get(other, other)
        if aliases[label] not in arms or label in arms:
            raise ValueError("Unknown or conflicting alias")
    return arms, aliases, deepcopy(replay_middle.COMBOS)


def pair_for(key):
    original = replay_middle.REVISED.get(key, key)
    arm = series()[0][original]
    if original != key:
        format_only = {
            "ru": ("Начните ответ с «Содержание:», затем один раз поставьте «Профиль:». "
                   "Напишите эти две метки простым текстом, без выделения и разделительных линий."),
            "en": ("Start with “Content:” and then write “Profile:” once. "
                   "Use the two plain labels in that order, without emphasis or horizontal rules."),
        }
        # Several methods share their first-stage template. Keep every
        # historical entry and all second-stage instructions byte-identical.
        arm = deepcopy(arm)
        edge = "\n\n---\n{text}"
        for lang, form in arm["summary"].items():
            if not form["text"].endswith(edge):
                raise ValueError("Missing summary boundary")
            form["text"] = form["text"][:-len(edge)] + "\n\n" + format_only[lang] + edge
        arm["note"] += " Revision b: explicit field order and canonical decorated labels."
    if key != "v57":
        arm = dict(arm, mode="rewrite" if arm["kind"] == "direct" else "commission")
    return dict(arm, id=version(key), key=key)
