"""XGBoost v2 - Predicción de impago (UCI). Test intacto: early stopping en validación."""
import pandas as pd, matplotlib.pyplot as plt, json
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, RocCurveDisplay
from xgboost import XGBClassifier, plot_importance

df = pd.read_excel("default of credit card clients.xls", header=1)
y = df["default payment next month"]; X = df.drop(columns=["ID","default payment next month"]).copy()
X["utilizacion_media"] = X[[f"BILL_AMT{i}" for i in range(1,7)]].mean(axis=1) / X["LIMIT_BAL"].clip(lower=1)
X["ratio_pago"] = X[[f"PAY_AMT{i}" for i in range(1,7)]].sum(axis=1) / (X[[f"BILL_AMT{i}" for i in range(1,7)]].sum(axis=1).abs()+1)
X["retraso_max"] = X[[f"PAY_{i}" for i in [0,2,3,4,5,6]]].max(axis=1)

# 64% train / 16% validación / 20% test, estratificado. El test no se toca hasta evaluar.
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=.20, random_state=42, stratify=ytr)

def metrics(ytrue, p, thr=.5):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(ytrue, pred).ravel()
    return {"ROC_AUC": round(roc_auc_score(ytrue,p),4), "PR_AUC": round(average_precision_score(ytrue,p),4),
            "recall_impago": round(tp/(tp+fn),4), "precision_impago": round(tp/(tp+fp),4) if tp+fp else 0,
            "matriz": [[int(tn),int(fp)],[int(fn),int(tp)]]}

# Baseline honesto: regresión logística
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
base.fit(Xtr, ytr); p_base = base.predict_proba(Xte)[:,1]

model = XGBClassifier(n_estimators=500, learning_rate=.05, max_depth=4, subsample=.9,
    colsample_bytree=.9, scale_pos_weight=(ytr==0).sum()/(ytr==1).sum(),
    eval_metric="auc", early_stopping_rounds=50, random_state=42)
model.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
p = model.predict_proba(Xte)[:,1]

out = {"filas": len(df), "tasa_impago_%": round(y.mean()*100,2),
       "split": {"train": len(Xtr), "validacion": len(Xval), "test": len(Xte)},
       "mejor_iteracion": int(model.best_iteration),
       "baseline_logistica": metrics(yte, p_base),
       "xgboost": metrics(yte, p),
       "umbrales_xgboost": {str(t): metrics(yte, p, t) for t in (.3,.4,.5)}}
json.dump(out, open("resultados_v2.json","w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))

fig, ax = plt.subplots(figsize=(8,5)); plot_importance(model, max_num_features=15, ax=ax)
plt.tight_layout(); plt.savefig("importancia_variables_v2.png", dpi=200)
fig, ax = plt.subplots(figsize=(7,5))
RocCurveDisplay.from_predictions(yte, p, ax=ax, name="XGBoost")
RocCurveDisplay.from_predictions(yte, p_base, ax=ax, name="Regresión logística")
plt.tight_layout(); plt.savefig("curva_roc_v2.png", dpi=200)
pd.DataFrame({"variable": X.columns, "importancia": model.feature_importances_}).sort_values(
    "importancia", ascending=False).to_csv("importancia_v2.csv", index=False)
