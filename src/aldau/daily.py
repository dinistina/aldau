"""The daily run the owner starts by hand: teacher labelling + synthetic ads, within the quota.

Usage (from the project root):
    python -m aldau.daily                      # 8 teacher requests + 4 synthetic requests
    python -m aldau.daily --teacher 8 --synth 0
    python -m aldau.daily --status             # what was done today, nothing is sent

Why one command: the free Gemini key allows only about 20 requests a day (retries count
too). The owner's split (2026-11-29): 8 requests for the teacher, 4 for synthetic ads, the
rest stays for the bot. The command prints what it will send and asks y/n first.

Rules built in (owner's decisions):
- teacher: one ad per request (batch 1), the same teacher as before (model from .env,
  prompt v2), answers go to the shared cache data/cache/teacher.jsonl; GOLD ads first —
  they are needed for the "teacher vs human" row of the benchmark;
- synthetic ads are only SAVED (data/synthetic/); the model is retrained after the EXPO;
- 429 (daily quota) or 503 (server busy) -> stop everything for today. A second run on
  the same day is refused; try again tomorrow morning (08:00–11:00 Almaty);
- each request gets at most 1 retry (not 4 as in `teacher label`): retries eat the same
  daily quota, and after a 503 the owner does not retry the same day anyway;
- no scheduled tasks: the owner starts this himself.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from aldau import llm, synth
from aldau.cascade import BUDGET_PATH
from aldau.collect import GOLD_PATH, RAW_PATH, read_ads
from aldau.features import PriceReference
from aldau.schema import Ad
from aldau.teacher import (
    CACHE_PATH,
    PAUSE_SECONDS,
    PROMPT_VERSION,
    cache_key,
    export_labels,
    label_ads,
    read_cache,
)

STATE_PATH = Path("data/cache/daily_state.json")
TEACHER_PER_DAY = 8
SYNTH_PER_DAY = 4
RETRIES = 1


@dataclass
class DayState:
    date: str
    teacher_requests: int = 0  # attempts sent today (a failed attempt also costs quota)
    synth_requests: int = 0
    stopped: str | None = None  # why today's runs stopped (429 / 503), None if not


def read_state(path: Path = STATE_PATH, today: str | None = None) -> DayState:
    today = today or date.today().isoformat()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("date") == today:
            return DayState(**data)
    return DayState(date=today)  # a new day starts from zero


def write_state(state: DayState, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(state), ensure_ascii=False), encoding="utf-8")


def gold_first(raw: list[Ad], gold_ids: set[str]) -> list[Ad]:
    """Raw ads in the order the teacher labels them: gold ads first, then the rest.

    Both groups keep the file order, so the order is the same every day.
    """
    return [ad for ad in raw if ad.id in gold_ids] + [ad for ad in raw if ad.id not in gold_ids]


def teacher_todo(raw: list[Ad], gold_ids: set[str], model: str,
                 cache_path: Path = CACHE_PATH) -> list[Ad]:
    cache = read_cache(cache_path)
    return [ad for ad in gold_first(raw, gold_ids) if cache_key(ad, model) not in cache]


class CountingAsk:
    """Wraps llm.complete_json: counts attempts and remembers the error that stopped us."""

    def __init__(self, ask: Callable[..., dict] | None = None, retries: int = RETRIES):
        self.ask = ask or llm.complete_json
        self.retries = retries
        self.calls = 0
        self.error: llm.LLMError | None = None

    def __call__(self, prompt: str, schema: type[BaseModel]) -> dict:
        self.calls += 1
        try:
            return self.ask(prompt, schema, retries=self.retries)
        except llm.LLMError as error:
            self.error = error
            raise


def stop_reason(error: Exception | None) -> str | None:
    if isinstance(error, llm.QuotaError):
        return f"429, дневной лимит: {error}"
    if isinstance(error, llm.OverloadedError):
        return f"503 / сервер перегружен: {error}"
    return None


def run_teacher(todo: list[Ad], prices: PriceReference, model: str, n: int,
                ask: CountingAsk, pause: float = PAUSE_SECONDS,
                cache_path: Path = CACHE_PATH) -> list[str]:
    """Label up to n ads, one per request; stop at the first 429 / 503. Returns labelled ids."""
    report = label_ads(todo[:n], prices, model, batch_size=1, pause=pause,
                       cache_path=cache_path, ask=ask, max_overloaded=1)
    for problem in report.problems:
        print(f"  ! {problem}")
    return report.labelled


def run_synth(n: int, ask: CountingAsk, model: str, **paths) -> int:
    """Make up to n synthetic requests; stop at the first API error. Returns ads kept."""
    kept = 0
    for i in range(n):
        try:
            result = synth.generate_one(ask=ask, model=model, **paths)
        except llm.LLMError as error:
            print(f"  Остановка синтетики: {error}")
            break
        kept += len(result.kept)
        dropped = f", отброшено {len(result.dropped)} ({', '.join(sorted(set(result.dropped)))})" \
            if result.dropped else ""
        print(f"  запрос {i + 1}/{n}: {result.task.kind} ({result.task.label}, {result.lang}) — "
              f"сохранено {len(result.kept)}{dropped}")
    return kept


def bot_calls_today(path: Path = BUDGET_PATH) -> int:
    if not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("count", 0) if data.get("date") == date.today().isoformat() else 0


def main() -> None:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="Daily teacher labelling + synthetic ads.")
    parser.add_argument("--teacher", type=int, default=TEACHER_PER_DAY, help="teacher requests")
    parser.add_argument("--synth", type=int, default=SYNTH_PER_DAY, help="synthetic requests")
    parser.add_argument("--status", action="store_true", help="only show today's numbers")
    parser.add_argument("--yes", action="store_true", help="do not ask y/n")
    args = parser.parse_args()
    load_dotenv()

    model = llm.model_id()
    state = read_state()
    raw = read_ads(RAW_PATH)
    gold_ids = {ad.id for ad in read_ads(GOLD_PATH)}
    todo = teacher_todo(raw, gold_ids, model)
    gold_left = sum(ad.id in gold_ids for ad in todo)
    teacher_n = min(max(args.teacher - state.teacher_requests, 0), len(todo))
    synth_n = max(args.synth - state.synth_requests, 0)

    print(f"Модель: {model}, промпт {PROMPT_VERSION}. Сегодня {state.date}.")
    print(f"Уже сегодня: учитель {state.teacher_requests}, синтетика {state.synth_requests}, "
          f"бот {bot_calls_today()} запросов.")
    print(f"Учитель: gold без метки {gold_left} из {len(gold_ids)}, всего без метки {len(todo)}.")
    print(synth.summary())
    if state.stopped:
        print(f"Сегодня уже была остановка ({state.stopped}). Повтор — завтра утром.")
        return
    if args.status:
        return
    worst = (teacher_n + synth_n) * (RETRIES + 1)
    print(f"\nПлан: учитель {teacher_n} запросов (по 1 объявлению), синтетика {synth_n} "
          f"запросов (по {synth.ADS_PER_REQUEST} объявлений). "
          f"С повторами — не больше {worst} обращений к API.")
    if teacher_n + synth_n == 0:
        print("Дневная норма выполнена.")
        return
    if not args.yes and input("Продолжить? (y/n) > ").strip().lower() != "y":
        print("Отменено, запросов не было.")
        return

    prices = PriceReference(min_count=3).fit(raw)
    if teacher_n:
        print(f"\nУчитель ({teacher_n}):")
        ask = CountingAsk()
        labelled = run_teacher(todo, prices, model, teacher_n, ask)
        state.teacher_requests += ask.calls
        state.stopped = stop_reason(ask.error)
        write_state(state)
        print(f"  размечено: {len(labelled)}; всего с меткой учителя: "
              f"{export_labels(raw, model)}")
    if synth_n and not state.stopped:
        print(f"\nСинтетика ({synth_n}):")
        ask = CountingAsk()
        kept = run_synth(synth_n, ask, model)
        state.synth_requests += ask.calls
        state.stopped = stop_reason(ask.error)
        write_state(state)
        print(f"  сохранено сейчас: {kept}; {synth.summary()}")
    if state.stopped:
        print(f"\nОстановка: {state.stopped}. Всё полученное сохранено; продолжить завтра утром.")


if __name__ == "__main__":
    main()
