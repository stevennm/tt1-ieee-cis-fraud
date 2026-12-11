# Detección de fraude transaccional (IEEE-CIS)

Trabajo Final de Especialización — Maestría en Explotación de Datos y Descubrimiento del Conocimiento, FCEyN, UBA (2026).
Autor: Steven Martins.

Pipeline reproducible de detección de fraude sobre el dataset IEEE-CIS Fraud Detection (Vesta Corporation, 2019). Compara cuatro modelos supervisados y mide, mediante un experimento ablativo, cuánto aportan las 339 variables anónimas (V1–V339) frente a las 51 variables interpretables del dominio.

---

## 1. Reproducibilidad

### 1.1 Software

- **Python 3.13.9** (compatible desde 3.11; la biblioteca SHAP requiere ≤ 3.12, ver §1.2).
- **uv** como gestor de entornos (opcional; alternativa `pip` + `venv`).
- Probado en Windows 11. En Linux/macOS basta con ajustar la constante `ROOT` (§1.4).

Las versiones exactas de cada biblioteca están en `requirements.txt` y en la Tabla 5 del documento.

### 1.2 Instalación

```bash
# Opción A — uv
uv run --with-requirements requirements.txt python scripts/05_train.py

# Opción B — pip
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux/macOS
pip install -r requirements.txt
```

SHAP tiene un conflicto de dependencias con Python 3.13. Los scripts 14 y 16 se corren aparte:

```bash
uv run --with-requirements requirements.txt --with "shap==0.46.0" python scripts/14_shap_lgbm.py
```

### 1.3 Datos

Descargar `train_transaction.csv` y `train_identity.csv` de https://www.kaggle.com/c/ieee-fraud-detection/data y colocarlos en `data/`. Los datos no están versionados.

### 1.4 Rutas

Cada script define `ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")`. Reemplazarla por la ruta local del repositorio en los scripts de `scripts/`.

### 1.5 Orden de ejecución

Los scripts escriben en `output/` y `plots/`, que no están versionados.

```
scripts/01_inspect.py                # inspección del esquema
scripts/02_eda.py                    # análisis exploratorio general (Figuras 1, 3 y 4)
scripts/04_eda_anon.py               # análisis de las variables V* (Figura 2)
scripts/05_train.py                  # regresión logística, Random Forest y XGBoost, k=3
scripts/11_optuna.py                 # búsqueda de hiperparámetros (sección 3.6)
scripts/12_train_lgbm.py             # LightGBM, k=3
scripts/13_experiment_v_lgbm.py      # experimento con y sin variables V* (sección 4.2)
scripts/14_shap_lgbm.py              # SHAP sobre el modelo completo (sección 4.3)
scripts/16_shap_fp_interpretable.py  # SHAP de falsos positivos, modelo sin V* (sección 4.4)
scripts/08_plots_results.py          # Figuras 5 y 6
scripts/17_replot_shap_es.py         # Figuras 7 y 8
scripts/15_build_pdf_e4.py           # documento final en PDF
```

Tiempo total aproximado: 1 h 15 min en una máquina de escritorio. Los pasos más largos son `05_train.py` (~25 min) y `11_optuna.py` (~15 min).

---

## 2. Estructura del repositorio

```
.
├── README.md
├── requirements.txt     # versiones exactas
├── .gitignore
└── scripts/             # pipeline completo (01–17)
```

Carpetas generadas localmente, no versionadas: `data/` (CSV de Kaggle), `output/` (métricas, rankings y figuras), `plots/` (figuras del análisis exploratorio).

---

## 3. Resultados principales

- **Mejor modelo**: LightGBM, con PR-AUC = 0,775, ROC-AUC = 0,962 y F1 = 0,584 (umbral 0,5), en validación cruzada estratificada de 3 particiones, semilla 42.
- **Aporte de las variables anónimas**: entrenar el mismo modelo con y sin las 339 variables V\* da una diferencia de +0,0108 de PR-AUC, del orden del desvío entre particiones. La señal predictiva está en las variables interpretables: contadores por tarjeta, monto, atributos de tarjeta, dirección y dominio de correo.
