# Aldau

[![CI](https://github.com/dinistina/aldau/actions/workflows/ci.yml/badge.svg)](https://github.com/dinistina/aldau/actions/workflows/ci.yml)

*Aldau* (алдау) means "deception" in Kazakh.

A scam-ad detector for Kazakhstan marketplaces (OLX.kz / Kolesa.kz / Krisha.kz style ads in
Russian and Kazakh). It estimates the fraud risk of an ad, explains **why** it looks suspicious
and tells the buyer what to check. It runs as a Telegram bot, in the terminal and on a local web
page — the last two fully offline.

> Student project (2nd-year IT, ML minor), built for Technopark EXPO, December 2026.
> A prototype: small data, honest numbers, known weaknesses listed below.

## Why

Online fraud is growing in Kazakhstan while other fraud is not: in the first half of 2025 the
Prosecutor General reported **12,390 online fraud cases, 25 % more than a year earlier**, while
the total number of fraud cases fell by 0.7 %
([The Astana Times, 21 July 2025](https://astanatimes.com/2025/07/online-fraud-surges-despite-overall-decline-in-cases/)).
Many schemes start with an ordinary-looking classified ad: a flat whose owner is "abroad" and
sends the keys after a prepayment, a phone sold through a fake "OLX delivery" link, a car that is
"already at customs". Aldau looks for these patterns before the buyer sends any money.

## How it works

The idea is **knowledge distillation**: a large LLM (the *teacher*) analyses ads and explains its
decision; a small local model (the *student*) learns from labelled ads and answers in about a
millisecond, offline and for free. At inference the student answers first and asks the teacher
only when it is unsure (a *cascade*).

```mermaid
flowchart LR
    subgraph data["Data (collected by hand, no scraping)"]
        A["real ads<br/>(copied from marketplaces)"]
        B["case_based ads<br/>(scam schemes rewritten<br/>from news and memos)"]
        S["synthetic ads<br/>(LLM, training only)"]
    end
    A & B --> M["mask personal data<br/>phones, names, links"]
    S --> M
    M --> G["gold set<br/>human labels,<br/>never used for training"]
    M --> T["training set<br/>human labels now,<br/>teacher labels later"]
    T --> ST["student<br/>char TF-IDF + 13 regex signals + price<br/>→ logistic regression"]
    M --> TE["teacher LLM<br/>Gemini (free tier)<br/>label, risk, signals, explanation"]
    TE -. "labels (in progress)" .-> T
    ST & TE --> BM["benchmark on gold"]
    G --> BM
```

```mermaid
flowchart LR
    U["ad text<br/>(Telegram / terminal / web)"] --> P["mask personal data,<br/>find regex signals"]
    P --> ST["student risk"]
    ST --> L{"level"}
    R["rules for known schemes<br/>e.g. card details via link → 🔴<br/>seller cannot meet → at least 🟡"] --> L
    L -- "🟢 low / 🔴 high" --> ANS["answer: level, reasons,<br/>what to check, disclaimer"]
    L -- "🟡 unsure" --> TE["teacher LLM<br/>one attempt, 30 s, 10 per day"]
    TE -- "answer" --> ANS
    TE -- "timeout / quota / error" --> ANS
    ANS --> FB["👍 / 👎 feedback<br/>SQLite log, masked text only"]
```

- **Student:** character n-grams (they cope with Kazakh endings and typos) plus 13 hand-written
  fraud signals in Russian and Kazakh (prepayment, "seller cannot meet", fake delivery link,
  "from abroad / at customs", pressure, messenger only, …) and the price compared with similar ads.
- **Rules:** a small rule layer raises the level for known schemes the student is too small to
  learn (it has seen a fake delivery link in only 2 training ads). The answer says when a rule
  raised the level.
- **Teacher:** an LLM with a prompt describing Kazakhstan scam schemes and what is *not* a scam
  by itself (a deposit for a long-term rent, booking with a registered company, dealers). All LLM
  calls go through one module, every answer is cached on disk, and every script that calls the API
  has a request limit and asks before it starts.

## Results (preliminary, 2026-11-29)

Gold set: 120 human-labelled ads (37 scam, of them only **9 real**; 28 scam are rewritten cases).
Full report with charts: [reports/benchmark.md](reports/benchmark.md) (in Russian).

| variant | precision | recall | recall on real scam | PR-AUC |
|---|---|---|---|---|
| student: text only (chosen by cross-validation) | 0.97 | 0.81 | 0.22 (2 of 9) | 0.96 |
| student: signals + price only | 0.67 | 0.95 | 0.89 (8 of 9) | 0.94 |
| student: text + signals (**demo**, chosen after looking at gold) | 0.79 | 0.84 | 0.78 (7 of 9) | 0.91 |
| demo + rules, any warning (🟡 or 🔴) | 0.73 | 0.97 | 0.89 (8 of 9) | — |
| teacher (Gemini, prompt v2) | 8 of 120 gold ads labelled so far, all legit, 8 of 8 agree | | | |
| Claude Fable teacher, Claude Haiku zero-shot, rubert-tiny2 student | not run (paid / after the EXPO) | | | |

What these numbers do and do not show:

- **The demo variant was chosen after looking at the gold results**, so its numbers are
  optimistic. The honest, pre-registered result is "text only".
- **Style leak.** A simple classifier can tell a rewritten case from a real ad by its text alone
  (cross-validated ROC-AUC 1.00 on all human-labelled ads, 0.89 among scam ads only). All scam ads
  in training are rewritten cases, so the text model partly learned *how a rewritten case reads*
  rather than *what a scam looks like* — that is why it catches only 2 of 9 real scam ads. Only
  the `real` slice says something about real marketplace ads, and it has 9 scam examples.
- **Main known error:** honest daily rents and dealers that take a booking prepayment are flagged
  as scam (all 8 false alarms of the demo model on gold are such ads).
- The free teacher allows about 20 requests a day, so its labels arrive slowly (gold first);
  the benchmark is rebuilt with `python -m aldau.benchmark` as they come in.

## Run it

Python 3.11+, from the project root, in a virtual environment:

```bash
pip install -e ".[dev,ml,bot,llm]"
python -m aldau.train_baseline        # train the student -> models/baseline.joblib (needs data/)
python -m aldau.check --file docs/demo_ads.txt   # offline, in the terminal
python -m aldau.web                   # offline, local page http://127.0.0.1:8000
python -m aldau.bot                   # Telegram bot; --no-teacher = no LLM requests at all
```

Settings live in `.env` (copy `.env.example`): `TELEGRAM_BOT_TOKEN`, `LLM_PROVIDER`, `LLM_MODEL`
and the API key of the provider. The data and the trained model are not in the repository (they
are collected by hand and stay on the author's machine), so `train_baseline` needs your own
labelled ads in `data/raw/ads.jsonl`.

### The bot in Docker

The image contains only the code and the libraries the bot needs; the model, the data folder and
the secrets are mounted at run time:

```bash
docker build -t aldau-bot .
docker run --rm --env-file .env -v "$PWD/models:/app/models:ro" -v "$PWD/data:/app/data" aldau-bot
# without the teacher:
docker run --rm --env-file .env -v "$PWD/models:/app/models:ro" -v "$PWD/data:/app/data" aldau-bot python -m aldau.bot --no-teacher
```

(On Windows PowerShell write `${PWD}` instead of `$PWD`.) Run only one copy of the bot per token:
Telegram refuses a second one with a `Conflict` error. The image pins the scikit-learn version the
model was saved with ([docker/requirements-bot.txt](docker/requirements-bot.txt)).

### Development

```bash
ruff check src tests
pytest -q                             # tests never call a real API (the LLM is mocked)
python -m aldau.benchmark             # reports/benchmark.md + charts, from cached answers only
python -m aldau.daily --status        # daily teacher labelling + synthetic ads (quota-limited)
```

## Data, limitations and ethics

- **No scraping.** Ads are collected by hand in small numbers; there is no crawler.
- **Privacy.** Phone numbers, e-mails, names, usernames and links are masked before an ad is
  stored or sent to any model. The bot log stores only the masked ad text, the risks and the
  👍/👎 feedback — nothing about the Telegram user.
- **Origins are kept apart.** Every ad records whether it is `real`, `case_based` or `synthetic`.
  Synthetic ads are for training only; the gold set contains only human-written, human-labelled
  ads and is never used for training (a test checks there is no overlap). Every metric is reported
  separately for `real` and `case_based` ads.
- **Small and biased data.** A few hundred ads, not a random sample of any marketplace, almost no
  real scam texts yet (they are removed quickly; more are being collected from victims'
  screenshots). A new test set of live ads is planned after the EXPO for a clean check.
- **Advisory only.** Every answer ends with a disclaimer: the result is a probability, not a
  verdict. A legitimate seller may be flagged and a scam may pass; the decision stays with the
  person.

## Project layout

```
src/aldau/   collect · features · teacher · llm · synth · train_baseline · student
             cascade · explain · check · web · bot/ · evaluate · benchmark · daily
tests/       pytest, LLM calls mocked
reports/     eda.md, baseline.md, benchmark.md (+ charts) — numbers and ids only, no ad texts
docs/        PLAN.md (roadmap), LEARNING_LOG.md, DATA_GUIDE.md, DEMO.md (in Russian)
```
