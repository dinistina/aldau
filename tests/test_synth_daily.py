"""Phase 4 (synthetic ads) and the daily run — with fake LLM answers, no real API."""

import json

import pytest

from aldau import daily, llm, synth
from aldau.collect import GOLD_PATH, RAW_PATH, append_ad, build_ad, read_ads
from aldau.features import PriceReference
from aldau.teacher import TeacherBatch


def item(n, text=None, **extra):
    return {"title": f"Товар {n}", "text": text or f"Продаю вещь номер {n}, состояние отличное, "
            f"звоните 8701123456{n % 10}, отдам за {n} тысяч", "price_kzt": 10_000 + n,
            "city": "Алматы", **extra}


def fake_synth_answer(n=10):
    def ask(prompt, schema, **kwargs):
        assert schema is synth.SynthBatch
        return {"ads": [item(i) for i in range(n)]}
    return ask


@pytest.fixture
def paths(tmp_path):
    return {"synth_path": tmp_path / "synth.jsonl", "requests_path": tmp_path / "requests.jsonl",
            "pool_paths": [tmp_path / "synth.jsonl"]}


# --- synth ------------------------------------------------------------------------------


def test_tasks_mix_scam_and_legit_and_kazakh():
    assert [t.label for t in synth.TASKS[:4]] == ["scam", "legit", "scam", "legit"]
    langs = [synth.language_for(i) for i in range(10)]
    assert langs.count("kk") == 4


def test_prompt_names_the_task_and_forbids_personal_data():
    prompt = synth.build_prompt(synth.SCAMS[0], "kk")
    assert "аренда квартир" in prompt and "казахском" in prompt
    assert "[PHONE]" in prompt and "мошенник" in prompt  # the word appears only in the ban


def test_generated_ads_are_synthetic_labelled_masked_and_saved(paths):
    result = synth.generate_one(ask=fake_synth_answer(), model="m", **paths)
    assert result.number == 0 and result.task == synth.TASKS[0]
    ads = read_ads(paths["synth_path"])
    assert len(ads) == len(result.kept) > 0
    assert all(ad.origin == "synthetic" and ad.label == "scam" for ad in ads)
    assert all("[PHONE]" in ad.text and "87011" not in ad.text for ad in ads)
    assert all(ad.source_note.startswith("synth #0: rent_owner_away") for ad in ads)
    lines = paths["requests_path"].read_text(encoding="utf-8").splitlines()
    log = [json.loads(line) for line in lines]
    assert log[0]["task"] == "rent_owner_away" and log[0]["kept"] == len(ads)


def test_next_request_takes_the_next_task(paths):
    synth.generate_one(ask=fake_synth_answer(1), model="m", **paths)
    other = "Совсем другой текст про стиральную машину LG, самовывоз, проверка на месте"
    second = synth.generate_one(ask=lambda p, s, **k: {"ads": [item(99, text=other)]},
                                model="m", **paths)
    assert second.number == 1 and second.task == synth.TASKS[1] and second.task.label == "legit"


def test_near_copies_short_and_broken_items_are_dropped(paths):
    same = "Сдаю квартиру в центре, хозяин в Москве, ключи после оплаты на карту, пишите"
    answer = {"ads": [item(1, text=same), item(2, text=same + "!"), item(3, text="коротко"),
                      {"title": "без текста"}]}
    result = synth.generate_one(ask=lambda p, s, **k: answer, model="m", **paths)
    assert len(result.kept) == 1
    assert sorted(result.dropped) == ["bad item", "near-copy", "too short"]


def test_ads_close_to_collected_ones_are_dropped(tmp_path, paths):
    collected = tmp_path / "raw.jsonl"
    text = "Продаю холодильник Samsung, двухкамерный, рабочий, самовывоз из Караганды, торг"
    append_ad(collected, build_ad("olx", "техника", "Холодильник", text))
    paths["pool_paths"] = [collected, paths["synth_path"]]
    result = synth.generate_one(ask=lambda p, s, **k: {"ads": [item(1, text=text)]},
                                model="m", **paths)
    assert result.kept == [] and result.dropped == ["near-copy"]


def test_api_error_saves_nothing_and_keeps_the_task(paths):
    def busy(prompt, schema, **kwargs):
        raise llm.OverloadedError("503")
    with pytest.raises(llm.OverloadedError):
        synth.generate_one(ask=busy, model="m", **paths)
    assert not paths["synth_path"].exists() and synth.requests_done(paths["requests_path"]) == 0


def test_synthetic_ads_never_go_to_raw_or_gold():
    assert synth.SYNTH_PATH not in (RAW_PATH, GOLD_PATH)
    assert synth.SYNTH_PATH.parent.name == "synthetic"


# --- daily ------------------------------------------------------------------------------


def ad(n):
    return build_ad("olx", "телефоны", f"Телефон {n}", f"Продаю телефон номер {n}, звоните")


def test_gold_ads_come_first_in_the_same_order():
    raw = [ad(i) for i in range(5)]
    gold_ids = {raw[3].id, raw[1].id}
    order = daily.gold_first(raw, gold_ids)
    assert [a.id for a in order] == [raw[1].id, raw[3].id, raw[0].id, raw[2].id, raw[4].id]


def test_state_resets_on_a_new_day(tmp_path):
    path = tmp_path / "state.json"
    daily.write_state(daily.DayState("2026-11-28", 8, 4, "503"), path)
    assert daily.read_state(path, today="2026-11-28").stopped == "503"
    assert daily.read_state(path, today="2026-11-29") == daily.DayState("2026-11-29")


def teacher_answer(prompt, schema, **kwargs):
    assert schema is TeacherBatch and kwargs == {"retries": 1}
    ad_id = prompt.split('"id": "')[1].split('"')[0]
    return {"results": [{"id": ad_id, "label": "legit", "risk_score": 0.1, "signals": [],
                         "explanation_ru": "ок"}]}


def test_teacher_labels_one_ad_per_request_and_counts_calls(tmp_path):
    raw = [ad(i) for i in range(4)]
    ask = daily.CountingAsk(teacher_answer)
    cache = tmp_path / "cache.jsonl"
    labelled = daily.run_teacher(raw, PriceReference().fit(raw), "m", 3, ask, pause=0,
                                 cache_path=cache)
    assert labelled == [a.id for a in raw[:3]] and ask.calls == 3 and ask.error is None
    assert [a.id for a in daily.teacher_todo(raw, set(), "m", cache)] == [raw[3].id]


def test_teacher_stops_at_the_first_busy_server(tmp_path):
    raw = [ad(i) for i in range(4)]

    def busy(prompt, schema, **kwargs):
        raise llm.OverloadedError("503 high demand")
    ask = daily.CountingAsk(busy)
    labelled = daily.run_teacher(raw, PriceReference().fit(raw), "m", 4, ask, pause=0,
                                 cache_path=tmp_path / "c.jsonl")
    assert labelled == [] and ask.calls == 1
    assert daily.stop_reason(ask.error).startswith("503")


def test_synth_stops_on_quota(paths):
    def quota(prompt, schema, **kwargs):
        raise llm.QuotaError("429 quota")
    ask = daily.CountingAsk(quota)
    assert daily.run_synth(3, ask, "m", **paths) == 0
    assert ask.calls == 1 and daily.stop_reason(ask.error).startswith("429")
