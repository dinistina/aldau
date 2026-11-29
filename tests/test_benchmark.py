"""Benchmark helpers (Phase 6): metrics, table rows, the style-leak check."""

import math

import numpy as np

from aldau import benchmark
from aldau.collect import build_ad


def test_binary_metrics_counts_and_rates():
    predicted = np.array([True, True, False, False, True])
    is_scam = np.array([True, False, True, False, True])
    m = benchmark.binary_metrics(predicted, is_scam)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == 2 / 3 and m["recall"] == 2 / 3


def test_pr_auc_needs_both_classes_and_a_score():
    assert math.isnan(benchmark.pr_auc(None, np.array([True, False])))
    assert math.isnan(benchmark.pr_auc(np.array([0.2, 0.9]), np.array([True, True])))
    assert benchmark.pr_auc(np.array([0.1, 0.9]), np.array([False, True])) == 1.0


def ad(n, label="legit", origin="real", text=None, t=False):
    a = build_ad("olx", "телефоны", f"Объявление {n}", text or f"Продаю вещь номер {n}",
                 label=label, origin=origin)
    return a.model_copy(update={"not_from_text": t})


def test_main_table_shows_recall_on_real_and_without_t():
    ads = [ad(1, "scam", "real"), ad(2, "scam", "real", t=True), ad(3, "scam", "case_based"),
           ad(4)]
    v = benchmark.Variant("v", ads, np.array([True, False, True, False]))
    row = benchmark.main_table([v])[2]
    assert "| 0.50 (1/2) |" in row  # real scam: 1 of 2 caught
    assert "| 1.00 (2/2) |" in row  # without the t ad: 2 of 2


def test_style_leak_finds_an_obvious_style_difference():
    real = [ad(i, text=f"продам телефон {i} самовывоз звоните вечером") for i in range(10)]
    case = [ad(100 + i, origin="case_based",
               text=f"Мошенник просил предоплату на карту, схема номер {i}") for i in range(10)]
    auc, n_real, n_case = benchmark.style_leak_auc(real + case)
    assert (n_real, n_case) == (10, 10) and auc > 0.9


def test_style_leak_needs_two_groups():
    auc, _, n_case = benchmark.style_leak_auc([ad(1), ad(2)])
    assert n_case == 0 and math.isnan(auc)
