"""Week 2 Task: Supervised Machine Learning Models with Scikit-learn.

Regression    : Diabetes dataset (predict disease progression)
Classification: Breast Cancer Wisconsin dataset (malignant vs benign)
Models        : Linear/Logistic Regression, Decision Tree, Random Forest, KNN
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

SEED = 42
out = {}

# ============================================================ REGRESSION
X, y = load_diabetes(return_X_y=True, as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
reg_models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=SEED),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7)),
}
reg_rows = []
for name, m in reg_models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    cv = cross_val_score(m, X, y, cv=5, scoring="r2").mean()
    reg_rows.append({"Model": name,
                     "MAE": round(mean_absolute_error(yte, p), 2),
                     "RMSE": round(float(np.sqrt(mean_squared_error(yte, p))), 2),
                     "R2": round(r2_score(yte, p), 3),
                     "CV R2": round(cv, 3)})
    print("REG", reg_rows[-1])
reg = pd.DataFrame(reg_rows)
best_reg = reg.sort_values("R2", ascending=False).iloc[0]["Model"]

# actual vs predicted for best regression model
bm = reg_models[best_reg]
pb = bm.predict(Xte)
plt.figure(figsize=(4.5, 4))
plt.scatter(yte, pb, alpha=.7)
lim = [min(yte.min(), pb.min()), max(yte.max(), pb.max())]
plt.plot(lim, lim, "r--"); plt.xlabel("Actual"); plt.ylabel("Predicted")
plt.title(f"{best_reg}: actual vs predicted"); plt.tight_layout()
plt.savefig("reg_actual_vs_pred.png", dpi=150); plt.close()

# ============================================================ CLASSIFICATION
Xc, yc = load_breast_cancer(return_X_y=True, as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.2, random_state=SEED, stratify=yc)
clf_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
}
clf_rows, cms = [], {}
for name, m in clf_models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    cv = cross_val_score(m, Xc, yc, cv=5, scoring="accuracy").mean()
    clf_rows.append({"Model": name,
                     "Accuracy": round(accuracy_score(yte, p), 3),
                     "Precision": round(precision_score(yte, p), 3),
                     "Recall": round(recall_score(yte, p), 3),
                     "F1": round(f1_score(yte, p), 3),
                     "CV Accuracy": round(cv, 3)})
    cms[name] = confusion_matrix(yte, p).tolist()
    print("CLF", clf_rows[-1])
clf = pd.DataFrame(clf_rows)
best_clf = clf.sort_values(["Accuracy", "F1"], ascending=False).iloc[0]["Model"]

# confusion matrix for best classifier
cm = np.array(cms[best_clf])
plt.figure(figsize=(4, 3.6))
plt.imshow(cm, cmap="Oranges")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
plt.xticks([0, 1], ["Malignant", "Benign"]); plt.yticks([0, 1], ["Malignant", "Benign"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{best_clf}: confusion matrix")
plt.tight_layout(); plt.savefig("clf_confusion.png", dpi=150); plt.close()

# feature importance from Random Forest
rf = clf_models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=Xc.columns).sort_values().tail(8)
plt.figure(figsize=(6, 3.6)); imp.plot.barh(color="#E8743B")
plt.title("Random Forest: top 8 feature importances"); plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150); plt.close()

# model comparison bar charts
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
reg.set_index("Model")["R2"].plot.bar(ax=ax[0], color="#E8743B", rot=20)
ax[0].set_title("Regression: R2 on test set"); ax[0].set_ylabel("R2")
clf.set_index("Model")["Accuracy"].plot.bar(ax=ax[1], color="#3B7DE8", rot=20)
ax[1].set_title("Classification: accuracy on test set"); ax[1].set_ylim(.8, 1)
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150); plt.close()

out = {"reg": reg_rows, "clf": clf_rows, "best_reg": best_reg, "best_clf": best_clf,
       "cm": cms, "top_features": list(imp.index[::-1][:3]),
       "reg_shape": [int(len(X)), int(X.shape[1])], "clf_shape": [int(len(Xc)), int(Xc.shape[1])]}
json.dump(out, open("results.json", "w"), indent=2)
reg.to_csv("regression_results.csv", index=False)
clf.to_csv("classification_results.csv", index=False)
print("best reg:", best_reg, "| best clf:", best_clf, "| top features:", out["top_features"])
