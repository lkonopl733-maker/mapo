# -*- coding: cp1251 -*-
from typing import Dict, List, Tuple

# Опис ознак (0 — наявність властивості, 1 — відсутність)
FEATURE_NAMES = {
    1: "X1 (1 — округла форма; 0 — не округла)",
    2: "X2 (1 — висока яскравість; 0 — не висока яскравість)",
    3: "X3 (1 — великий розмір; 0 — не великий розмір)",
}

# Усі вихідні дані з таблиці (рядки 1-26), для варіанта 3 беремо індекси 3..14 включно
ALL_DATA: List[Tuple[int, str, Tuple[int, int, int]]] = [
    (1, "A", (1, 0, 0)),
    (2, "A", (1, 0, 1)),
    (3, "B", (0, 1, 1)),
    (4, "A", (1, 1, 0)),
    (5, "B", (0, 1, 0)),
    (6, "B", (1, 1, 1)),
    (7, "A", (0, 0, 0)),
    (8, "B", (0, 0, 1)),
    (9, "A", (1, 0, 0)),
    (10, "B", (0, 1, 1)),
    (11, "B", (1, 0, 1)),
    (12, "A", (1, 1, 0)),
    (13, "B", (0, 1, 0)),
    (14, "A", (0, 0, 0)),
    (15, "A", (1, 0, 1)),
    (16, "B", (1, 1, 1)),
    (17, "A", (1, 1, 0)),
    (18, "B", (0, 0, 1)),
    (19, "B", (0, 1, 1)),
    (20, "A", (1, 0, 0)),
    (21, "A", (0, 0, 0)),
    (22, "B", (0, 1, 0)),
    (23, "A", (1, 0, 1)),
    (24, "B", (1, 1, 1)),
    (25, "B", (0, 0, 1)),
    (26, "A", (1, 1, 0)),
]

TRAIN_DATA = [row for row in ALL_DATA if 3 <= row[0] <= 14]
Q_OBJECT = (1, 0, 1)


def fit_naive_bayes(
    samples: List[Tuple[int, str, Tuple[int, int, int]]]
) -> Dict[str, object]:
    """Оцінює n(C), P(C), частоти n(C, j, v) та згладжені умовні ймовірності P(X_j=v|C)."""
    n_total = len(samples)
    class_counts = {"A": 0, "B": 0}
    # feat_counts[class_label][feature_idx_0_based][val_0_or_1]
    feat_counts = {
        "A": [[0, 0], [0, 0], [0, 0]],
        "B": [[0, 0], [0, 0], [0, 0]],
    }

    for _, label, features in samples:
        class_counts[label] += 1
        for j, val in enumerate(features):
            feat_counts[label][j][val] += 1

    priors = {c: class_counts[c] / n_total for c in ("A", "B")}
    cond_probs = {"A": [[0.0, 0.0] for _ in range(3)], "B": [[0.0, 0.0] for _ in range(3)]}

    for c in ("A", "B"):
        denom = class_counts[c] + 2  # Згладжування Лапласа: +1 для 0 і +1 для 1
        for j in range(3):
            for v in (0, 1):
                cond_probs[c][j][v] = (feat_counts[c][j][v] + 1) / denom

    return {
        "n_total": n_total,
        "class_counts": class_counts,
        "priors": priors,
        "feat_counts": feat_counts,
        "cond_probs": cond_probs,
    }


def predict_object(
    model: Dict[str, object], x: Tuple[int, int, int]
) -> Dict[str, object]:
    """Обчислює S(A), S(B), нормовані ймовірності P(A|x), P(B|x) та прогноз (за рівності -> A)."""
    priors = model["priors"]
    cond_probs = model["cond_probs"]

    scores = {}
    factors = {}
    for c in ("A", "B"):
        c_factors = [priors[c]]
        for j, val in enumerate(x):
            c_factors.append(cond_probs[c][j][val])
        factors[c] = c_factors
        score = 1.0
        for f in c_factors:
            score *= f
        scores[c] = score

    total_score = scores["A"] + scores["B"]
    posteriors = {
        "A": scores["A"] / total_score if total_score > 0 else 0.0,
        "B": scores["B"] / total_score if total_score > 0 else 0.0,
    }

    # За точної рівності оцінок обирають клас A
    pred = "A" if scores["A"] >= scores["B"] else "B"
    return {
        "factors": factors,
        "scores": scores,
        "posteriors": posteriors,
        "prediction": pred,
    }


def main() -> None:
    print("=== ЛАБОРАТОРНА РОБОТА 6 — ВАРІАНТ 3 ===")
    print("Навчальні рядки: 3-14 (12 об'єктів), новий об'єкт q =", Q_OBJECT)
    print("\n1. Зміст ознак:")
    for j in (1, 2, 3):
        print(f"  {FEATURE_NAMES[j]}")

    print("\n2. Навчальна вибірка (варіант 3):")
    print("  No | Клас | X1 | X2 | X3")
    for row_id, label, (x1, x2, x3) in TRAIN_DATA:
        print(f"  {row_id:2d} |  {label}   |  {x1} |  {x2} |  {x3}")

    model = fit_naive_bayes(TRAIN_DATA)
    counts = model["class_counts"]
    priors = model["priors"]
    fcounts = model["feat_counts"]
    cprobs = model["cond_probs"]

    print("\n3. Кількість об'єктів класів та апріорні ймовірності:")
    for c in ("A", "B"):
        print(f"  n({c}) = {counts[c]}, P({c}) = {counts[c]}/{model['n_total']} = {priors[c]:.4f}")

    print("\n4. Частоти ознак та згладжені умовні ймовірності (згладжування Лапласа):")
    for c in ("A", "B"):
        print(f"  Клас {c} (n({c}) = {counts[c]}, знаменник = {counts[c] + 2}):")
        for j in range(3):
            n0, n1 = fcounts[c][j][0], fcounts[c][j][1]
            p0, p1 = cprobs[c][j][0], cprobs[c][j][1]
            s_check = p0 + p1
            print(
                f"    X{j+1}: n0={n0}, n1={n1} | "
                f"P(X{j+1}=0|{c})={n0+1}/{counts[c]+2}={p0:.4f}, "
                f"P(X{j+1}=1|{c})={n1+1}/{counts[c]+2}={p1:.4f} | сума={s_check:.4f}"
            )

    res_q = predict_object(model, Q_OBJECT)
    print(f"\n5. Прогноз для нового об'єкта q = {Q_OBJECT}:")
    for c in ("A", "B"):
        f_str = " * ".join(f"{val:.6f}" for val in res_q["factors"][c])
        print(f"  S({c}) = {f_str} = {res_q['scores'][c]:.6f}")
    print(f"  Нормовані ймовірності: P(A|q) = {res_q['posteriors']['A']:.4f}, P(B|q) = {res_q['posteriors']['B']:.4f}")
    print(f"  Прогноз для q: {res_q['prediction']}")

    # 6. Перевірка Leave-One-Out (LOO)
    print("\n6. Перевірка leave-one-out (12 ітерацій):")
    print("  No | Справжній | Прогноз | Співпадіння")
    loo_records = []
    for idx in range(len(TRAIN_DATA)):
        test_sample = TRAIN_DATA[idx]
        train_fold = TRAIN_DATA[:idx] + TRAIN_DATA[idx + 1 :]
        fold_model = fit_naive_bayes(train_fold)
        fold_pred = predict_object(fold_model, test_sample[2])["prediction"]
        true_label = test_sample[1]
        match = "ТАК" if fold_pred == true_label else "НІ"
        loo_records.append((test_sample[0], true_label, fold_pred))
        print(f"  {test_sample[0]:2d} |     {true_label}     |    {fold_pred}    |     {match}")

    # 7. Матриця помилок та метрики (B — позитивний клас)
    tp = fp = fn = tn = 0
    for _, y_true, y_pred in loo_records:
        if y_true == "B" and y_pred == "B":
            tp += 1
        elif y_true == "A" and y_pred == "B":
            fp += 1
        elif y_true == "B" and y_pred == "A":
            fn += 1
        elif y_true == "A" and y_pred == "A":
            tn += 1

    print("\n7. Матриця помилок (позитивний клас — B):")
    print("                 | Прогноз B | Прогноз A")
    print(f"  Справжній B    |  TP = {tp:2d}   |  FN = {fn:2d}")
    print(f"  Справжній A    |  FP = {fp:2d}   |  TN = {tn:2d}")

    total_loo = tp + fp + fn + tn
    accuracy = (tp + tn) / total_loo if total_loo > 0 else 0.0

    prec_denom = tp + fp
    precision = tp / prec_denom if prec_denom > 0 else 0.0

    rec_denom = tp + fn
    recall = tp / rec_denom if rec_denom > 0 else 0.0

    f1_denom = precision + recall
    f1 = (2 * precision * recall) / f1_denom if f1_denom > 0 else 0.0

    print("\n8. Показники якості за LOO:")
    print(f"  Accuracy  = ({tp} + {tn}) / {total_loo} = {accuracy:.4f}")
    print(
        f"  Precision = {tp} / ({tp} + {fp}) = {precision:.4f}"
        + (" (знаменник = 0 -> 0)" if prec_denom == 0 else "")
    )
    print(
        f"  Recall    = {tp} / ({tp} + {fn}) = {recall:.4f}"
        + (" (знаменник = 0 -> 0)" if rec_denom == 0 else "")
    )
    print(
        f"  F1-score  = 2*P*R/(P+R) = {f1:.4f}"
        + (" (знаменник = 0 -> 0)" if f1_denom == 0 else "")
    )

    # 9. Вплив ознак на рішення для q = (1, 0, 1)
    print(f"\n9. Вплив ознак для q = {Q_OBJECT} (відношення P(x_j|B) / P(x_j|A)):")
    for j, val in enumerate(Q_OBJECT):
        p_b = cprobs["B"][j][val]
        p_a = cprobs["A"][j][val]
        ratio = p_b / p_a
        favored = "B" if ratio > 1 else ("A" if ratio < 1 else "рівний вплив")
        print(
            f"  X{j+1}={val}: P(X{j+1}={val}|B)={p_b:.4f}, P(X{j+1}={val}|A)={p_a:.4f} "
            f"-> відношення B/A = {ratio:.4f} (сприяє {favored})"
        )


if __name__ == "__main__":
    main()
