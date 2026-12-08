"""Small known inputs for exercising the CLI without any original corpus."""
from pipeline.io import canonical, save, write_bytes


_TEXT = {
    "en": [
        "The researcher returned to the small river to measure the water level after the rain.",
        "A narrow bridge crosses the stream where the older map shows a road through the forest.",
        "We recorded the time and the height on paper so the next team could repeat the observation.",
        "The second reading changed after a fallen branch moved and the current became faster.",
        "One student checked each number against the original notebook before drawing the final graph.",
        "A wider channel near the village held more water although the surface appeared almost still.",
        "In the morning the group followed the same path and compared the two marks on the wall.",
        "That difference helped explain why the observer had written a question beside the first result.",
    ],
    "ru": [
        "После дождя исследователь вернулся к небольшой реке и измерил уровень воды у старого моста.",
        "На карте тропа пересекала ручей там, где сейчас находилась узкая деревянная переправа.",
        "Время наблюдения и высоту записали в журнал, чтобы другая группа могла повторить измерение.",
        "Второй отсчёт изменился после того, как ветка сместилась и течение заметно ускорилось.",
        "Студент сверил каждое число с исходной записью перед построением итогового графика.",
        "В широком русле возле деревни воды было больше, хотя поверхность казалась почти неподвижной.",
        "Утром группа прошла тем же маршрутом и сравнила две отметки на каменной стене.",
        "Это различие помогло объяснить вопрос, который наблюдатель записал рядом с первым результатом.",
    ],
}


def fixture(root, slug):
    lang = slug.rsplit("-", 1)[-1]
    sentences = _TEXT[lang]
    rows = []
    for i, label in enumerate(("human", "human", "machine", "machine")):
        # Labels exercise the grouping only; every line is a hand-constructed fixture.
        order = sentences[i:] + sentences[:i]
        rows.append({"topic_id": f"fixture-{i%2}", "lang": "eng" if lang == "en" else "ru",
                     "label": "human" if label == "human" else "ai", "data_type": "fixture",
                     "text": " ".join(order + [sentences[i], sentences[(i+2)%8]])})
    folder = root / slug
    write_bytes(folder / "test.jsonl", b"".join(canonical(r)+b"\n" for r in rows))
    save(folder / "source.json", {"dataset": slug, "source_url": "local:research_reproduction/smoke.py",
                                  "revision": "pipeline-fixture-v1", "scope": "Four constructed fixture documents",
                                  "complete_corpus": False, "split_evidence": "Assigned for this technical test",
                                  "format": "native"})
