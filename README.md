# Predicción de impago con XGBoost (v2 corregida)
Proyecto de portfolio de Guillem Huertas: modelo de Machine Learning para predecir impago en tarjetas de crédito.
## Dataset
UCI Machine Learning Repository — Default of Credit Card Clients: 30.000 clientes, tasa de impago 22,12%.
Fuente: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
## Enfoque
- Feature engineering financiero: utilización media del límite, ratio de pago y retraso máximo.
- Split estratificado train 19.200 / validación 4.800 / test 6.000. Early stopping solo en validación; el test se usa una vez, al evaluar.
- Baseline de regresión logística para comparar, y XGBoost con scale_pos_weight por desbalanceo.
- Evaluación con ROC-AUC y PR-AUC, no solo accuracy.
## Resultados (test, 6.000 clientes)
- Regresión logística: ROC-AUC 0,7252 | PR-AUC 0,4915
- XGBoost: ROC-AUC 0,7820 | PR-AUC 0,5578 | Recall de impagos 63,5% | Precisión 45,8%
Interpretación: útil para priorizar revisión de riesgo, no para denegar automáticamente. Con umbral 0,3 el recall sube al 89,2% pero la precisión cae al 30,2%: el umbral es una decisión de negocio, no del modelo.
## Ejecutar
pip install xgboost scikit-learn pandas matplotlib xlrd
python train_xgboost_v2.py
