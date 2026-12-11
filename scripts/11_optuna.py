"""Optuna search ligero sobre XGBoost — 25 trials, 1 fold holdout estratificado.
Guarda output/optuna_best.json + figs/14_optuna_history.png + figs/15_optuna_importance.png.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
import xgboost as xgb
import optuna

import importlib.util
spec = importlib.util.spec_from_file_location("train05", Path(__file__).parent / "05_train.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
OUT  = ROOT / "output"; FIG = OUT / "figs"; FIG.mkdir(exist_ok=True, parents=True)
SEED = 42
N_TRIALS = 25

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    df = t.load_data()
    X, y = t.preprocess(df, use_v=True)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()
    log(f"holdout: train={Xtr.shape} val={Xva.shape}  pos_weight={pos_w:.2f}")

    def objective(trial):
        params = dict(
            n_estimators       = trial.suggest_int("n_estimators", 200, 600, step=100),
            max_depth          = trial.suggest_int("max_depth", 4, 10),
            learning_rate      = trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            subsample          = trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree   = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight   = trial.suggest_int("min_child_weight", 1, 20),
            reg_lambda         = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha          = trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            gamma              = trial.suggest_float("gamma", 0.0, 5.0),
            scale_pos_weight   = pos_w,
            tree_method        = "hist",
            eval_metric        = "aucpr",
            n_jobs             = -1,
            random_state       = SEED,
        )
        clf = xgb.XGBClassifier(**params)
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        prob = clf.predict_proba(Xva)[:, 1]
        score = float(average_precision_score(yva, prob))
        log(f"  trial {trial.number:02d}: PR-AUC={score:.4f}")
        return score

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    log(f"best PR-AUC = {study.best_value:.4f}")
    log(f"best params = {study.best_params}")

    out = {
        "n_trials": N_TRIALS,
        "best_value_pr_auc": study.best_value,
        "best_params": study.best_params,
        "trials": [{"number": tr.number, "value": tr.value, "params": tr.params}
                   for tr in study.trials],
    }
    (OUT / "optuna_best.json").write_text(json.dumps(out, indent=2))
    log(f"saved {OUT/'optuna_best.json'}")

    # history plot
    vals = [tr.value for tr in study.trials if tr.value is not None]
    best_so_far = np.maximum.accumulate(vals)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(range(1, len(vals)+1), vals, "o", color="#94a3b8", label="trial")
    ax.plot(range(1, len(vals)+1), best_so_far, "-", color="#1d4ed8", lw=2.2, label="mejor hasta aquí")
    ax.set_xlabel("Trial"); ax.set_ylabel("PR-AUC (holdout)")
    ax.set_title(f"Optuna — {N_TRIALS} trials")
    ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "14_optuna_history.png", dpi=140); plt.close()
    log(f"saved {FIG/'14_optuna_history.png'}")

    # importance plot
    try:
        imp = optuna.importance.get_param_importances(study)
        if imp:
            names = list(imp.keys())[::-1]
            vals2 = [imp[n] for n in names]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.barh(names, vals2, color="#7c3aed")
            ax.set_xlabel("Importancia (fANOVA)")
            ax.set_title("Importancia de hiperparámetros")
            plt.tight_layout(); plt.savefig(FIG / "15_optuna_importance.png", dpi=140); plt.close()
            log(f"saved {FIG/'15_optuna_importance.png'}")
    except Exception as e:
        log(f"importance plot skipped: {e!r}")

    log("DONE.")

if __name__ == "__main__":
    main()
