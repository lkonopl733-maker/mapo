# -*- coding: cp1251 -*-
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Вихідні дані 
# Позитивний клас: 'B', негативний клас: 'A'
data = [
    (3, "A", 0.57),
    (4, "B", 0.63),
    (5, "A", 0.43),
    (6, "B", 0.71),
    (7, "A", 0.36),
    (8, "B", 0.49),
    (9, "A", 0.62),
    (10, "B", 0.88),
    (11, "A", 0.29),
    (12, "B", 0.54),
    (13, "A", 0.46),
    (14, "B", 0.76),
]

df = pd.DataFrame(data, columns=["id", "true_class", "score"])
thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]


def evaluate_threshold(frame: pd.DataFrame, t: float) -> dict:
  """Обчислює матрицю помилок та метрики якості для заданого порога t."""
  pred = np.where(frame["score"] >= t, "B", "A")
  y_true = frame["true_class"].to_numpy()

  tp = int(np.sum((y_true == "B") & (pred == "B")))
  fp = int(np.sum((y_true == "A") & (pred == "B")))
  fn = int(np.sum((y_true == "B") & (pred == "A")))
  tn = int(np.sum((y_true == "A") & (pred == "A")))

  assert tp + fp + fn + tn == len(frame), (
      "Сума елементів матриці помилок має дорівнювати кількості об'єктів!"
  )

  total = tp + fp + fn + tn
  accuracy = (tp + tn) / total if total > 0 else 0.0

  prec_denom = tp + fp
  precision = tp / prec_denom if prec_denom > 0 else 0.0

  rec_denom = tp + fn
  recall = tp / rec_denom if rec_denom > 0 else 0.0

  spec_denom = tn + fp
  specificity = tn / spec_denom if spec_denom > 0 else 0.0

  f1_denom = precision + recall
  f1 = (2 * precision * recall / f1_denom) if f1_denom > 0 else 0.0

  return {
      "t": t,
      "TP": tp,
      "FP": fp,
      "FN": fn,
      "TN": tn,
      "accuracy": accuracy,
      "precision": precision,
      "recall": recall,
      "specificity": specificity,
      "F1": f1,
      "pred": pred,
  }


# Перевірка для t = 0.50
res_050 = evaluate_threshold(df, 0.50)
print("=== Перевірка для порога t = 0.50 ===")
detail_050 = df.copy()
detail_050["pred_0.50"] = res_050["pred"]


def classify_error(row):
  if row["true_class"] == "B" and row["pred_0.50"] == "B":
    return "TP"
  if row["true_class"] == "A" and row["pred_0.50"] == "B":
    return "FP"
  if row["true_class"] == "B" and row["pred_0.50"] == "A":
    return "FN"
  return "TN"


detail_050["type"] = detail_050.apply(classify_error, axis=1)
print(detail_050.to_string(index=False))
print(
    f"TP={res_050['TP']}, FP={res_050['FP']}, FN={res_050['FN']},"
    f" TN={res_050['TN']} (сума ="
    f" {res_050['TP']+res_050['FP']+res_050['FN']+res_050['TN']})\n"
)

# Обчислення для всіх порогів на точних значеннях
results = [evaluate_threshold(df, t) for t in thresholds]
exact_df = pd.DataFrame([{k: v for k, v in r.items() if k != "pred"} for r in results])

# Таблиця для звіту з округленням до 3 знаків
report_df = exact_df.copy()
metric_cols = ["accuracy", "precision", "recall", "specificity", "F1"]
report_df[metric_cols] = report_df[metric_cols].round(3)

print("=== Таблиця результатів (округлено до 3 знаків для звіту) ===")
print(report_df.to_string(index=False))
print()

# Пошук найкращого порога за F1:
# максимізуємо F1, далі recall, мінімізуємо t
best_f1_row = max(
    results, key=lambda r: (r["F1"], r["recall"], -r["t"])
)

# Пошук порога з найбільшою accuracy:
# максимізуємо accuracy, далі F1, далі recall, мінімізуємо t
best_acc_row = max(
    results, key=lambda r: (r["accuracy"], r["F1"], r["recall"], -r["t"])
)

print(
    f"Найкращий поріг за F1: t = {best_f1_row['t']:.2f} "
    f"(F1 = {best_f1_row['F1']:.6f}, recall = {best_f1_row['recall']:.6f},"
    f" accuracy = {best_f1_row['accuracy']:.6f})"
)
print(
    f"Найкращий поріг за accuracy: t = {best_acc_row['t']:.2f} "
    f"(accuracy = {best_acc_row['accuracy']:.6f},"
    f" F1 = {best_acc_row['F1']:.6f}, recall = {best_acc_row['recall']:.6f})"
)

# Побудова графіка precision та recall від порога t
plt.figure(figsize=(8, 5))
plt.plot(
    exact_df["t"],
    exact_df["precision"],
    marker="o",
    linewidth=2,
    label="Precision",
)
plt.plot(
    exact_df["t"],
    exact_df["recall"],
    marker="s",
    linewidth=2,
    label="Recall",
)
plt.title("Залежність Precision та Recall від порога рішення t (Варіант 3)")
plt.xlabel("Поріг рішення t")
plt.ylabel("Значення показника")
plt.xticks(thresholds)
plt.ylim(-0.05, 1.05)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig("precision_recall_vs_threshold_v3.png", dpi=300)
plt.show()
