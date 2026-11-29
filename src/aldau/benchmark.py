"""Phase 6 (free part): the benchmark table on gold -> reports/benchmark.md + 2 charts.

Run from the project root:
    python -m aldau.benchmark

What is compared (all on the human-labelled gold set, which training never sees):
- student "text only", "features only" — trained here in memory on the training ads, the
  same way as train_baseline (C and threshold chosen by cross-validation on train only);
- student "text + features" — the saved demo model models/baseline.joblib (read only);
- the same + rules (the bot's levels: 🔴 counts as scam; and "🟡 or 🔴" counts as an alert);
- the teacher (Gemini from .env, prompt v2) — only on the gold ads it has labelled so far
  (from the cache: no request is sent here), plus the student on the SAME ads for a fair
  comparison;
- Fable teacher, Haiku zero-shot, rubert-tiny2, student on teacher labels, full cascade:
  "not run" (paid, or after the EXPO).

Every metric is shown for all gold, real only and case_based only; recall also without the
ads marked "по тексту не распознать" (t). The report contains ids and numbers only, no ad texts.
Plus the style-leak check: can a simple classifier tell `origin` (real / case_based) from
the text alone? If yes, the style gives away the origin, and through it the label.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from aldau import llm
from aldau.cascade import level_for
from aldau.collect import GOLD_PATH, RAW_PATH, read_ads
from aldau.eda import auc_strength, roc_auc
from aldau.evaluate import ad_signals, fmt, latency_ms, slices, worst_misses
from aldau.schema import Ad
from aldau.teacher import PROMPT_VERSION, cached_labels
from aldau.train_baseline import (
    MODEL_PATH,
    assert_no_overlap,
    load,
    split_train_gold,
    train,
)

REPORT_PATH = Path("reports/benchmark.md")
PR_PLOT = Path("reports/benchmark_pr.png")
CONFUSION_PLOT = Path("reports/benchmark_confusion.png")
SEED = 42


# --- metrics ----------------------------------------------------------------------------


def binary_metrics(predicted: np.ndarray, is_scam: np.ndarray) -> dict:
    tp = int((predicted & is_scam).sum())
    fp = int((predicted & ~is_scam).sum())
    fn = int((~predicted & is_scam).sum())
    tn = int((~predicted & ~is_scam).sum())
    return {
        "n": len(is_scam), "scam": int(is_scam.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else math.nan,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan,
    }


def pr_auc(score: np.ndarray | None, is_scam: np.ndarray) -> float:
    if score is None or not 0 < is_scam.sum() < len(is_scam):
        return math.nan
    return float(average_precision_score(is_scam, score))


class Variant:
    """One row of the benchmark: a yes/no answer per gold ad, and a score if there is one."""

    def __init__(self, name: str, ads: list[Ad], predicted: np.ndarray,
                 score: np.ndarray | None = None, latency: str = "—", cost: str = "0"):
        self.name, self.ads, self.predicted, self.score = name, ads, predicted, score
        self.latency, self.cost = latency, cost

    def subset(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        y = np.array([self.ads[i].label == "scam" for i in indices])
        score = self.score[indices] if self.score is not None else None
        return self.predicted[indices], y, score


def recall_text(variant: Variant, keep) -> str:
    idx = [i for i, ad in enumerate(variant.ads) if ad.label == "scam" and keep(ad)]
    caught = int(variant.predicted[idx].sum()) if idx else 0
    return f"{fmt(caught / len(idx)) if idx else '—'} ({caught}/{len(idx)})"


def main_table(variants: list[Variant]) -> list[str]:
    lines = [
        "| вариант | n | precision | recall | F1 | PR-AUC | recall real | recall без t "
        "| задержка | стоимость |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        predicted, y, score = v.subset(list(range(len(v.ads))))
        m = binary_metrics(predicted, y)
        lines.append(
            f"| {v.name} | {m['n']} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} "
            f"| {fmt(pr_auc(score, y))} | {recall_text(v, lambda ad: ad.origin == 'real')} "
            f"| {recall_text(v, lambda ad: not ad.not_from_text)} | {v.latency} | {v.cost} |"
        )
    return lines


def slices_table(variants: list[Variant]) -> list[str]:
    lines = [
        "| вариант | срез | n | scam | precision | recall | F1 | PR-AUC | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        for name, idx in slices(v.ads):
            if not idx:
                continue
            predicted, y, score = v.subset(idx)
            m = binary_metrics(predicted, y)
            lines.append(
                f"| {v.name} | {name} | {m['n']} | {m['scam']} | {fmt(m['precision'])} "
                f"| {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(pr_auc(score, y))} "
                f"| {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |"
            )
    return lines


# --- style leak -------------------------------------------------------------------------


def style_leak_auc(ads: list[Ad]) -> tuple[float, int, int]:
    """Cross-validated ROC-AUC of a TF-IDF + LogisticRegression that predicts origin
    (case_based = 1, real = 0) from the text. Returns (auc, n real, n case_based)."""
    y = np.array([ad.origin == "case_based" for ad in ads], dtype=int)
    n_case, n_real = int(y.sum()), int(len(y) - y.sum())
    folds = min(5, n_case, n_real)
    if folds < 2:
        return math.nan, n_real, n_case
    texts = [ad.title + "\n" + ad.text for ad in ads]
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                        sublinear_tf=True).fit_transform(texts)
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    score = cross_val_predict(model, x, y, cv=splitter, method="predict_proba")[:, 1]
    return roc_auc(list(score), list(y == 1)), n_real, n_case


def style_leak_section(human: list[Ad], gold_ids: set[str]) -> list[str]:
    groups = [
        ("все размеченные объявления людей (raw + gold)", human),
        ("только scam: настоящие против переписанных", [a for a in human if a.label == "scam"]),
        ("только gold", [a for a in human if a.id in gold_ids]),
    ]
    lines = [
        "## Проверка утечки стиля",
        "",
        "Простой классификатор (символьный TF-IDF 2–5 + LogisticRegression, 5-fold CV) учится "
        "угадывать по тексту `origin`: `case_based` (переписано человеком из новости или памятки) "
        "или `real` (скопировано с площадки). ROC-AUC 0.5 — угадать нельзя, 1.0 — стиль полностью "
        "выдаёт происхождение.",
        "",
        "| набор | real | case_based | ROC-AUC | насколько текст выдаёт origin |",
        "|---|---|---|---|---|",
    ]
    for name, ads in groups:
        auc, n_real, n_case = style_leak_auc(ads)
        strength = auc_strength(auc).replace("метку", "origin")
        lines.append(f"| {name} | {n_real} | {n_case} | {fmt(auc)} | {strength} |")
    return lines


# --- charts -----------------------------------------------------------------------------


def save_charts(curves: list[tuple[str, np.ndarray, np.ndarray]],
                points: list[tuple[str, float, float]],
                matrices: list[tuple[str, dict]]) -> None:
    import matplotlib

    matplotlib.use("Agg")  # no window: just write PNG files
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, score, y in curves:
        precision, recall, _ = precision_recall_curve(y, score)
        ax.plot(recall, precision, label=f"{name} (PR-AUC {average_precision_score(y, score):.2f})")
    styles = [("black", "s"), ("red", "D"), ("purple", "*")]  # not the colours of the curves
    for (name, recall, precision), (color, marker) in zip(points, styles, strict=False):
        if recall == recall and precision == precision:  # skip NaN (e.g. no scam labelled yet)
            ax.scatter([recall], [precision], color=color, marker=marker, s=70, zorder=3,
                       label=name)
    ax.set_xlabel("recall (доля пойманных scam)")
    ax.set_ylabel("precision (доля верных тревог)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title("PR-кривые на gold")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(PR_PLOT, dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(matrices), figsize=(3.6 * len(matrices), 3.6))
    for ax, (name, m) in zip(np.atleast_1d(axes), matrices, strict=True):
        grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(grid, cmap="Blues")
        for (row, col), value in np.ndenumerate(grid):
            ax.text(col, row, str(value), ha="center", va="center", fontsize=13,
                    color="white" if value > grid.max() / 2 else "black")
        ax.set_xticks([0, 1], ["legit", "scam"])
        ax.set_yticks([0, 1], ["legit", "scam"])
        ax.set_xlabel("ответ модели")
        ax.set_ylabel("метка человека")
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(CONFUSION_PLOT, dpi=120)
    plt.close(fig)


# --- the report -------------------------------------------------------------------------


def build(write_charts: bool = True) -> str:
    raw, gold = read_ads(RAW_PATH), read_ads(GOLD_PATH)
    gold = [ad for ad in gold if ad.label in ("scam", "legit")]
    train_ads, dropped = split_train_gold(raw, gold)
    assert_no_overlap(train_ads, gold)
    y = np.array([ad.label == "scam" for ad in gold])

    # 1. students
    students = {}
    for mode in ("text", "features"):
        model, _ = train(train_ads, modes=[mode])
        students[mode] = model
    demo = load(MODEL_PATH)
    students["both"] = demo
    names = {"text": "ученик: только текст", "features": "ученик: только признаки",
             "both": "ученик: текст + признаки (демо)"}
    variants, scores = [], {}
    for mode, model in students.items():
        score = model.risk(gold)
        scores[mode] = score
        variants.append(Variant(names[mode], gold, score >= model.threshold, score,
                                latency=f"{latency_ms(model, gold):.1f} мс"))

    # 2. the bot's levels (student + rules, no teacher)
    signals = [ad_signals(ad) for ad in gold]
    levels = [level_for(r, demo.threshold, s, True) for r, s in zip(scores["both"], signals,
                                                                    strict=True)]
    red = np.array([lv == "red" for lv in levels])
    alert = np.array([lv in ("yellow", "red") for lv in levels])
    variants.append(Variant("+ правила: 🔴 = scam", gold, red, latency="~1 мс"))
    variants.append(Variant("+ правила: 🟡 или 🔴 = тревога", gold, alert, latency="~1 мс"))

    # 3. the teacher: labels from the cache only (look the ad up by its raw version, which
    #    is what the teacher saw)
    teacher_model = llm.model_id()
    raw_by_id = {ad.id: ad for ad in raw}
    lookup = [raw_by_id.get(ad.id, ad) for ad in gold]
    labels = cached_labels(lookup, teacher_model)
    have = [i for i, ad in enumerate(gold) if ad.id in labels]
    teacher_rows = []
    if have:
        sub = [gold[i] for i in have]
        t_score = np.array([labels[ad.id].risk_score for ad in sub])
        t_pred = np.array([labels[ad.id].label == "scam" for ad in sub])
        teacher_rows = [
            Variant(f"учитель {teacher_model} ({PROMPT_VERSION})", sub, t_pred, t_score,
                    latency="секунды (9 с и > 20 с в замерах)",
                    cost="$0 (бесплатный ключ, ~20 запросов/день)"),
            Variant("ученик (демо) на тех же объявлениях", sub,
                    scores["both"][have] >= demo.threshold, scores["both"][have],
                    latency=variants[2].latency),
        ]
    variants += teacher_rows

    teacher_agreement = "ответов учителя на gold пока нет"
    if teacher_rows:
        sub = teacher_rows[0].ads
        same = sum((ad.label == "scam") == bool(p) for ad, p in zip(sub, teacher_rows[0].predicted,
                                                                   strict=True))
        sub_scam = sum(ad.label == "scam" for ad in sub)
        teacher_agreement = (f"совпадение с человеком: {same} из {len(sub)} (среди них scam: "
                             f"{sub_scam}; пока scam нет, precision и recall учителя не считаются)"
                             if not sub_scam else f"совпадение с человеком: {same} из {len(sub)}")

    not_run = [
        ("учитель Claude Fable", "not run (paid)"),
        ("Claude Haiku zero-shot", "not run (paid)"),
        ("ученик rubert-tiny2", "not run (после выставки)"),
        ("ученик на метках учителя", "not run (мало меток учителя; после выставки)"),
        ("полный каскад (ученик → учитель для 🟡)",
         "not run (нужны ответы учителя на все 🟡 из gold)"),
    ]

    # 4. charts
    if write_charts:
        curves = [(names[m], scores[m], y) for m in ("text", "features", "both")]
        red_m, alert_m = binary_metrics(red, y), binary_metrics(alert, y)
        points = [("демо + правила: красный = scam", red_m["recall"], red_m["precision"]),
                  ("демо + правила: жёлтый или красный", alert_m["recall"], alert_m["precision"])]
        demo_m = binary_metrics(scores["both"] >= demo.threshold, y)
        matrices = [("текст + признаки (демо)", demo_m), ("+ правила: красный = scam", red_m)]
        if teacher_rows:
            teacher = teacher_rows[0]
            teacher_m = binary_metrics(teacher.predicted,
                                       np.array([ad.label == "scam" for ad in teacher.ads]))
            points.append((f"учитель (n={len(have)}, только эти объявления)",
                           teacher_m["recall"], teacher_m["precision"]))
            matrices.append((f"учитель (n={len(have)})", teacher_m))
        save_charts(curves, points, matrices)

    # 5. style leak: every human-labelled ad once (gold label wins over the import label)
    gold_ids = {ad.id for ad in gold}
    human = {ad.id: ad for ad in raw if ad.label in ("scam", "legit") and ad.origin != "synthetic"}
    human.update({ad.id: ad for ad in gold})
    human_ads = list(human.values())

    # 6. worst misses of the demo model
    misses = worst_misses(demo, gold, scores["both"])[:10]

    real_scam = sum(ad.label == "scam" and ad.origin == "real" for ad in gold)
    lines = [
        "# Бенчмарк (Фаза 6, бесплатная часть)",
        "",
        "Собрано командой `python -m aldau.benchmark`. Только id и числа, без текстов объявлений.",
        "",
        "**Предварительно.** Gold ещё не заморожен (в него добавятся настоящие мошеннические "
        "тексты), "
        "а демо-вариант «текст + признаки» выбран владельцем ПОСЛЕ просмотра gold — его цифры "
        "оптимистичны. Честный, заранее выбранный по CV вариант — «только текст» (см. "
        "`reports/baseline.md`). Строку учителя сравнивайте только со строкой ученика «на тех же "
        "объявлениях».",
        "",
        f"- gold: {len(gold)} объявлений, scam {int(y.sum())} (настоящих real — {real_scam}), "
        f"case_based {sum(ad.origin == 'case_based' for ad in gold)}, "
        f"с пометкой t {sum(ad.not_from_text for ad in gold)}",
        f"- обучение ученика: объявления владельца, {len(train_ads)} шт. (gold и почти копии gold "
        f"исключены, таких копий: {len(dropped)}); синтетика в обучении не используется",
        f"- учитель: `{teacher_model}`, промпт {PROMPT_VERSION}, размечено объявлений gold: "
        f"{len(have)} из {len(gold)} (разметка идёт по ~8 в день, `python -m aldau.daily`); "
        f"{teacher_agreement}",
        "",
        "## Главная таблица (весь gold)",
        "",
        *main_table(variants),
        *[f"| {name} | — | — | — | — | — | — | — | — | {status} |" for name, status in not_run],
        "",
        "- «🔴 = scam»: ответ бота считается обвинением только на красном уровне; "
        "«🟡 или 🔴 = тревога»: любое предупреждение. PR-AUC для уровней не считается (нет "
        "непрерывной оценки).",
        "- recall real — доля пойманных настоящих мошеннических объявлений "
        "(главная слабость: их мало).",
        "",
        "## По срезам: весь gold / real / case_based",
        "",
        *slices_table(variants),
        "",
        "## Графики",
        "",
        f"![PR-кривые]({PR_PLOT.name})",
        "",
        f"![Матрицы ошибок]({CONFUSION_PLOT.name})",
        "",
        *style_leak_section(human_ads, gold_ids),
        "",
        "Как читать: если ROC-AUC близко к 1, переписанные кейсы отличаются от настоящих "
        "объявлений по тексту, и модель может ловить этот отличительный текст вместо схемы обмана. "
        "Классификатор не различает «стиль» и «содержание»: переписанные кейсы часто прямо "
        "называют "
        "схему, а настоящие объявления — нет. В любом случае высокие цифры на `case_based` почти "
        "ничего не говорят о настоящих объявлениях; честная оценка — срез `real` (а там пока всего "
        f"{real_scam} мошеннических объявлений, поэтому разброс большой). Строка «только scam» "
        "важнее всего: даже среди мошеннических объявлений переписанные легко отличить от "
        "настоящих — значит, обучающие scam (все `case_based`) плохо представляют настоящие.",
        "",
        "## 10 самых уверенных ошибок демо-ученика",
        "",
        "| id | метка человека | origin | t | риск ученика | сигналы |",
        "|---|---|---|---|---|---|",
        *[f"| {ad.id} | {ad.label} | {ad.origin} | {'да' if ad.not_from_text else ''} "
          f"| {r:.2f} | {', '.join(ad_signals(ad)) or '—'} |" for ad, r in misses],
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    argparse.ArgumentParser(description="Phase 6 benchmark on gold (no API requests).").parse_args()
    report = build()
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Готово: {REPORT_PATH}, {PR_PLOT}, {CONFUSION_PLOT}")


if __name__ == "__main__":
    main()
