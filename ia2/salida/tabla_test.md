| Modelo | PR-AUC (media ± desvío, 3 semillas) | PR-AUC ensamble | ROC-AUC | Brier | Precisión | Recall |
|---|---|---|---|---|---|---|
| Persistencia | — | 0.060 | 0.595 | 0.0075 | 0.005 | 1.00 |
| Climatología | — | 0.098 | 0.753 | 0.0054 | 0.005 | 1.00 |
| XGBoost sin clima | — | 0.149 | 0.882 | 0.0427 | 0.047 | 0.69 |
| XGBoost clima crudo | — | 0.147 | 0.882 | 0.0415 | 0.045 | 0.69 |
| XGBoost clima anomalía | — | 0.125 | 0.868 | 0.0741 | 0.042 | 0.67 |
| LSTM sin clima | 0.135 ± 0.005 | 0.140 | 0.854 | 0.0054 | 0.034 | 0.68 |
| LSTM clima anomalía | 0.119 ± 0.013 | 0.132 | 0.825 | 0.0051 | 0.026 | 0.71 |
| CNN sin clima | 0.150 ± 0.009 | 0.154 | 0.894 | 0.0049 | 0.042 | 0.70 |
| CNN clima anomalía | 0.140 ± 0.013 | 0.144 | 0.891 | 0.0051 | 0.045 | 0.68 |
| CNN + LSTM clima crudo | 0.141 ± 0.005 | 0.146 | 0.858 | 0.0053 | 0.041 | 0.67 |
| CNN + LSTM clima anomalía | 0.128 ± 0.009 | 0.141 | 0.866 | 0.0050 | 0.044 | 0.67 |
| CNN + LSTM sin clima | 0.135 ± 0.015 | 0.145 | 0.891 | 0.0050 | 0.044 | 0.68 |
| Azar (tasa de positivos) | — | 0.0053 | 0,5 | — | — | — |