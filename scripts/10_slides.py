"""HTML slide deck — Entrega 3."""
import base64
import json
from pathlib import Path

ROOT = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
PLOTS = ROOT / "plots"
FIGS  = ROOT / "output" / "figs"
OUT   = ROOT / "presentacion_E3.html"

with open(ROOT / "output" / "results.json") as f: R = json.load(f)
with open(ROOT / "output" / "experiment_v.json") as f: EV = json.load(f)

def b64(p): return base64.b64encode(Path(p).read_bytes()).decode()

img_product  = b64(PLOTS / "04_fraud_by_product.png")
img_identity = b64(PLOTS / "06_identity_coverage.png")
img_compare = b64(FIGS  / "12_model_compare.png")
img_vexp    = b64(FIGS  / "13_experiment_v.png")
img_shap    = b64(FIGS  / "10_shap_top20.png")
img_fp      = b64(FIGS  / "11_shap_fp.png")
img_optuna  = b64(FIGS  / "14_optuna_history.png")
img_optimp  = b64(FIGS  / "15_optuna_importance.png")

with open(ROOT / "output" / "optuna_best.json") as f: OPT = json.load(f)
opt_best   = OPT["best_value_pr_auc"]
opt_trials = OPT["n_trials"]

xgb  = R["models"]["xgboost"]["summary"]
lgbm = R["models"]["lightgbm"]["summary"]
rf   = R["models"]["rf"]["summary"]
lr   = R["models"]["logreg"]["summary"]
dpr = EV["delta_with_minus_without"]["pr_auc"]
wv  = EV["experiments"]["with_v"]["summary"]
nv  = EV["experiments"]["without_v"]["summary"]

S = []

S.append("""
<section class="cover">
  <div class="cover-inner">
    <div class="cover-tag">Taller de Tesis I — Entrega III · 2026</div>
    <h1>Detección de fraude transaccional<br/>en marketplaces</h1>
    <div class="cover-meta">
      <span>Steven Martins</span>
      <span class="dot">·</span>
      <span>Maestría en Explotación de Datos — FCEyN UBA</span>
    </div>
  </div>
</section>
""")

S.append("""
<section>
  <div class="kicker">01</div>
  <h1>Motivación</h1>
  <div class="cols">
    <div>
      <p>El fraude en pagos digitales generó pérdidas globales superiores a USD 48.000 millones en
      2023, con proyección a USD 107.000 millones en 2029 (Juniper Research, 2023).</p>
      <p>En marketplaces, el problema combina señales heterogéneas — dispositivo, comportamiento,
      datos de tarjeta — con etiquetas escasas y alta velocidad transaccional. Los patrones cambian
      con el tiempo, por lo que la interpretabilidad importa tanto como el desempeño.</p>
    </div>
    <div>
      <div class="quote">
        <p>¿Es posible predecir si una transacción de pago digital es fraudulenta a partir de sus
        características transaccionales y contextuales, y qué variables tienen mayor poder
        predictivo?</p>
        <span>Pregunta de investigación</span>
      </div>
    </div>
  </div>
</section>
""")

S.append("""
<section>
  <div class="kicker">02</div>
  <h1>Dataset</h1>
  <p class="lead">IEEE-CIS Fraud Detection (Vesta Corporation, 2019). Competencia pública de Kaggle.</p>
  <div class="cols">
    <div>
      <ul>
        <li>590.540 transacciones etiquetadas</li>
        <li>Dos tablas: <i>transaction</i> (394 cols) e <i>identity</i> (41 cols)</li>
        <li>Cobertura de identity: 24,4 % del total</li>
        <li>339 variables anonimizadas (V1–V339)</li>
      </ul>
    </div>
    <div>
      <table class="clean">
        <tr><th>Clase</th><th>Registros</th><th>%</th></tr>
        <tr><td>Legítimo</td><td>569.877</td><td>96,50</td></tr>
        <tr><td>Fraude</td><td>20.663</td><td>3,50</td></tr>
        <tr class="t"><td>Total</td><td>590.540</td><td>100</td></tr>
      </table>
    </div>
  </div>
  <p class="note">Las V* son variables anonimizadas — no se conoce su semántica.</p>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">03</div>
  <h1>EDA</h1>
  <div class="cols">
    <div class="stack">
      <img src="data:image/png;base64,{img_product}" class="fig small"/>
      <p class="cap">Tasa de fraude por ProductCD. La categoría C concentra 11,7 % de fraude
      (≈ 3× el promedio del dataset).</p>
    </div>
    <div class="stack">
      <img src="data:image/png;base64,{img_identity}" class="fig small"/>
      <p class="cap">Cobertura de la tabla identity. Aparece en 54,3 % de los fraudes y en
      22,7 % de los legítimos — la presencia del registro discrimina.</p>
    </div>
  </div>
</section>
""")

S.append("""
<section>
  <div class="kicker">04</div>
  <h1>Metodología</h1>
  <div class="cols">
    <div>
      <h3>Preprocesamiento</h3>
      <ol class="flow">
        <li><span class="num">1</span><div><b>Merge</b><span>transaction + identity por TransactionID</span></div></li>
        <li><span class="num">2</span><div><b>Missing</b><span>NaN preservado en árboles; mediana en baselines</span></div></li>
        <li><span class="num">3</span><div><b>Categóricas</b><span>frequency encoding (27 columnas)</span></div></li>
        <li><span class="num">4</span><div><b>Numéricas</b><span>estandarización para modelos lineales</span></div></li>
        <li><span class="num">5</span><div><b>Split</b><span>StratifiedKFold k = 3</span></div></li>
      </ol>
    </div>
    <div>
      <h3>Modelos</h3>
      <ul>
        <li>Regresión Logística</li>
        <li>Random Forest</li>
        <li>XGBoost</li>
        <li>LightGBM</li>
      </ul>
      <h3>Métricas</h3>
      <ul>
        <li>PR-AUC (principal)</li>
        <li>ROC-AUC</li>
        <li>F1@0.5</li>
      </ul>
    </div>
  </div>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">05</div>
  <h1>Resultados</h1>
  <p class="lead">Comparativa de los modelos sobre el dataset completo (3-fold).</p>
  <div class="cols">
    <img src="data:image/png;base64,{img_compare}" class="fig"/>
    <div>
      <table class="clean">
        <tr><th>Modelo</th><th>PR-AUC</th><th>ROC</th><th>F1</th></tr>
        <tr><td>Logística</td><td>{lr['pr_auc']['mean']:.3f}</td><td>{lr['roc_auc']['mean']:.3f}</td><td>{lr['f1']['mean']:.3f}</td></tr>
        <tr><td>Random Forest</td><td>{rf['pr_auc']['mean']:.3f}</td><td>{rf['roc_auc']['mean']:.3f}</td><td>{rf['f1']['mean']:.3f}</td></tr>
        <tr><td>XGBoost</td><td>{xgb['pr_auc']['mean']:.3f}</td><td>{xgb['roc_auc']['mean']:.3f}</td><td>{xgb['f1']['mean']:.3f}</td></tr>
        <tr class="t"><td>LightGBM</td><td>{lgbm['pr_auc']['mean']:.3f}</td><td>{lgbm['roc_auc']['mean']:.3f}</td><td>{lgbm['f1']['mean']:.3f}</td></tr>
      </table>
    </div>
  </div>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">06</div>
  <h1>Resultados — variables V*</h1>
  <p class="lead">LightGBM con las 339 V* vs el mismo modelo con las 51 variables interpretables.</p>
  <div class="cols">
    <img src="data:image/png;base64,{img_vexp}" class="fig"/>
    <div>
      <table class="clean">
        <tr><th>Variante</th><th>n feat</th><th>PR-AUC</th><th>ROC</th></tr>
        <tr><td>con V*</td><td>390</td><td>{wv['pr_auc']['mean']:.4f}</td><td>{wv['roc_auc']['mean']:.4f}</td></tr>
        <tr><td>sin V*</td><td>51</td><td>{nv['pr_auc']['mean']:.4f}</td><td>{nv['roc_auc']['mean']:.4f}</td></tr>
        <tr class="t"><td>Δ</td><td>+339</td><td>{dpr:+.4f}</td><td>{wv['roc_auc']['mean']-nv['roc_auc']['mean']:+.4f}</td></tr>
      </table>
      <p>La diferencia en PR-AUC es de {dpr:+.4f}. El modelo con 51 variables interpretables tiene
      un desempeño cercano al modelo con 390.</p>
    </div>
  </div>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">07</div>
  <h1>Resultados — SHAP</h1>
  <p class="lead">Ranking global de variables sobre 5.000 transacciones de validación.</p>
  <div class="cols">
    <img src="data:image/png;base64,{img_shap}" class="fig tall"/>
    <div>
      <ul>
        <li>El top lo lideran C13 (un conteo) y TransactionAmt.</li>
        <li>Predominan card1/2/5/6, los conteos C1–C14 y direcciones (addr1, dist1).</li>
        <li>Algunas V* aparecen en el ranking, pero el experimento de la slide
        anterior mostró que el modelo no las necesita — son redundantes con las
        interpretables.</li>
      </ul>
    </div>
  </div>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">08</div>
  <h1>Resultados — falsos positivos</h1>
  <p class="lead">SHAP en el subgrupo de transacciones legítimas marcadas como fraude
  (225 casos en la muestra).</p>
  <div class="cols">
    <img src="data:image/png;base64,{img_fp}" class="fig tall"/>
    <div>
      <ul>
        <li>El ranking en falsos positivos se parece al global.</li>
        <li>No hay una única variable que explique el error.</li>
        <li>Casos con perfil de riesgo similar al de un fraude real, pero con resultado legítimo.</li>
      </ul>
    </div>
  </div>
</section>
""")

S.append(f"""
<section>
  <div class="kicker">09</div>
  <h1>Conclusiones</h1>
  <div class="cols">
    <div>
      <ul>
        <li>Los modelos de gradient boosting (XGBoost y LightGBM) dan resultados
        similares y superan a Random Forest; la regresión logística queda muy lejos.</li>
        <li>Las métricas absolutas son medianas — ROC-AUC alto pero PR-AUC
        ~0,78 y F1 bajo — por debajo de los mejores resultados reportados
        sobre el dataset.</li>
        <li>Las V* anonimizadas aportan {dpr:+.4f} de PR-AUC sobre las 51
        interpretables — diferencia despreciable.</li>
        <li>El ranking SHAP coincide: las variables más importantes son
        interpretables del dominio.</li>
      </ul>
    </div>
    <div>
      <h3>Próximos pasos</h3>
      <ul>
        <li>Feature engineering manual sobre las variables interpretables</li>
        <li>Partición temporal (time-based split)</li>
        <li>Threshold con costos asimétricos (FN ≠ FP)</li>
        <li>Stacking / ensemble entre XGBoost y LightGBM</li>
      </ul>
    </div>
  </div>
</section>
""")

S.append("""
<section class="cover end">
  <div class="cover-inner">
    <h1>Gracias</h1>
  </div>
</section>
""")

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; width: 100%; }
body {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
  background: #000;
  color: #1a1a1a;
  overflow: hidden;
  font-feature-settings: "ss01", "cv11";
  -webkit-font-smoothing: antialiased;
  display: flex; align-items: center; justify-content: center;
}
.deck {
  position: relative;
  width: min(95vw, calc(95vh * 16 / 9));
  aspect-ratio: 16 / 9;
  max-height: 95vh;
}
section {
  position: absolute; inset: 0;
  display: none;
  background: #fafaf7;
  padding: 4.5% 5.5%;
  flex-direction: column;
  overflow: hidden;
  border-radius: 14px;
  box-shadow: 0 10px 40px rgba(0,0,0,0.5), 0 2px 8px rgba(0,0,0,0.3);
}
section.active { display: flex; }
section::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0;
  width: 4px; background: linear-gradient(180deg, #1d4ed8 0%, #7c3aed 100%);
  border-radius: 14px 0 0 14px;
}
.kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px; font-weight: 500; letter-spacing: 0.18em;
  color: #6b7280; text-transform: uppercase;
  margin-bottom: 14px;
}
h1 {
  font-size: 42px; font-weight: 700; letter-spacing: -0.025em;
  color: #0a0a0f; line-height: 1.1; margin-bottom: 18px;
}
h3 {
  font-size: 13px; font-weight: 600; letter-spacing: 0.08em;
  color: #1d4ed8; text-transform: uppercase;
  margin: 20px 0 10px;
}
p { font-size: 17px; line-height: 1.55; color: #1f2937; margin-bottom: 14px; }
p.lead { font-size: 19px; color: #4b5563; margin-bottom: 24px; max-width: 800px; font-weight: 400; }
p.note { font-size: 13px; color: #9ca3af; margin-top: 12px; font-style: italic; }
ul { list-style: none; padding: 0; }
li {
  font-size: 16px; line-height: 1.6; color: #1f2937;
  padding-left: 22px; position: relative; margin-bottom: 8px;
}
li::before {
  content: ""; position: absolute; left: 0; top: 11px;
  width: 6px; height: 6px; background: #1d4ed8; border-radius: 50%;
}
.cols {
  display: grid; grid-template-columns: 1fr 1fr;
  gap: 50px; align-items: start; flex: 1; min-height: 0;
}
.fig {
  width: 100%; max-height: 460px; object-fit: contain;
  border-radius: 10px; background: white;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 10px 30px rgba(0,0,0,0.06);
  padding: 12px;
}
.fig.tall { max-height: 520px; }
table.clean {
  width: 100%; border-collapse: collapse; font-size: 14px;
  font-feature-settings: "tnum";
}
table.clean th {
  text-align: left; padding: 10px 12px;
  font-weight: 600; color: #6b7280;
  border-bottom: 1px solid #e5e7eb;
  text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em;
}
table.clean td {
  padding: 12px; border-bottom: 1px solid #f3f4f6;
  color: #1f2937;
}
table.clean tr.t td {
  font-weight: 600; color: #0a0a0f;
  background: #f9fafb;
  border-bottom: none;
}
table.clean td:not(:first-child), table.clean th:not(:first-child) {
  text-align: right; font-family: 'JetBrains Mono', monospace;
}
.quote {
  background: white; border-left: 3px solid #1d4ed8;
  padding: 24px 28px; border-radius: 0 8px 8px 0;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.quote p { font-size: 18px; color: #1f2937; font-weight: 400; line-height: 1.55; margin-bottom: 12px; }
.quote span {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; color: #6b7280; letter-spacing: 0.1em; text-transform: uppercase;
}

/* COVER */
section.cover {
  background: #0a0a0f;
  color: #fafaf7;
  justify-content: center;
}
section.cover::before {
  background: linear-gradient(180deg, #3b82f6 0%, #a855f7 100%);
  border-radius: 14px 0 0 14px;
}
.cover-inner { max-width: 900px; }
.cover-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px; letter-spacing: 0.18em; color: #94a3b8;
  text-transform: uppercase; margin-bottom: 28px;
}
section.cover h1 {
  font-size: 56px; font-weight: 700; letter-spacing: -0.03em;
  color: #fafaf7; line-height: 1.05; margin-bottom: 18px;
}
.cover-sub {
  font-size: 22px; color: #94a3b8; font-weight: 400;
  margin-bottom: 50px;
}
.cover-meta {
  display: flex; flex-wrap: wrap; gap: 14px;
  font-size: 14px; color: #cbd5e1;
}
.cover-meta .dot { color: #475569; }
section.cover.end h1 { font-size: 72px; }

/* CONTROLS */
.present-btn {
  position: fixed; top: 20px; right: 20px; z-index: 200;
  background: #0a0a0f; color: #fafaf7;
  border: none; padding: 10px 18px;
  font-family: 'Inter', sans-serif; font-size: 13px; font-weight: 500;
  letter-spacing: 0.02em; border-radius: 8px; cursor: pointer;
  display: inline-flex; align-items: center; gap: 8px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.1), 0 4px 12px rgba(0,0,0,0.08);
  transition: transform 0.12s, box-shadow 0.12s;
}
.present-btn:hover { transform: translateY(-1px); box-shadow: 0 2px 4px rgba(0,0,0,0.12), 0 8px 20px rgba(0,0,0,0.12); }
.present-btn::before { content: "▶"; font-size: 9px; }
:fullscreen .present-btn { display: none; }

.arrow {
  position: fixed; top: 50%; transform: translateY(-50%);
  background: transparent; border: none; cursor: pointer;
  width: 48px; height: 80px; font-size: 28px; color: #cbd5e1;
  z-index: 100; opacity: 0; transition: opacity 0.2s, color 0.15s;
  font-family: 'Inter', sans-serif; font-weight: 300;
}
body:hover .arrow { opacity: 1; }
.arrow:hover { color: #0a0a0f; }
.arrow.prev { left: 10px; }
.arrow.next { right: 10px; }

.nav {
  position: fixed; bottom: 18px; right: 22px; z-index: 100;
  font-family: 'JetBrains Mono', monospace; font-size: 11px;
  color: #6b7280; letter-spacing: 0.06em;
  background: rgba(255,255,255,0.7); backdrop-filter: blur(6px);
  padding: 6px 12px; border-radius: 6px;
  border: 1px solid rgba(0,0,0,0.04);
}
section.cover ~ .nav, section.cover.end ~ .nav { color: #94a3b8; background: rgba(10,10,15,0.6); }

.progress {
  position: fixed; left: 0; top: 0; height: 2px;
  background: linear-gradient(90deg, #3b82f6, #a855f7);
  transition: width 0.25s ease; z-index: 150;
}

/* Fluid sizes — scale with viewport so it works in fullscreen */
.deck { font-size: clamp(10px, 1.05vw, 22px); }
h1 { font-size: 2.6em; }
section.cover h1 { font-size: 3.4em; }
section.cover.end h1 { font-size: 4.2em; }
h3 { font-size: 0.82em; }
p { font-size: 1.05em; }
p.lead { font-size: 1.18em; }
p.note { font-size: 0.82em; }
li { font-size: 1em; }
.kicker { font-size: 0.75em; }
.cover-tag { font-size: 0.75em; }
.cover-sub { font-size: 1.35em; }
.cover-meta { font-size: 0.88em; }
table.clean { font-size: 0.86em; }
table.clean th { font-size: 0.68em; }
.quote p { font-size: 1.12em; }
.quote span { font-size: 0.68em; }
.fig { max-height: 60%; }
.fig.tall { max-height: 70%; }
.fig.small { max-height: 38vh; }
.stack { display: flex; flex-direction: column; gap: 10px; }
.cap { font-size: 0.85em; color: #6b7280; line-height: 1.45; margin: 0; }
ol.flow { list-style: none; padding: 0; margin: 12px 0; position: relative; }
ol.flow::before {
  content: ""; position: absolute; left: 16px; top: 16px; bottom: 16px;
  width: 2px; background: linear-gradient(180deg, #1d4ed8, #7c3aed);
  opacity: 0.25;
}
ol.flow li {
  display: flex; align-items: flex-start; gap: 14px;
  padding: 8px 0; position: relative;
}
ol.flow li::before { display: none; }
ol.flow .num {
  flex: 0 0 34px; height: 34px; border-radius: 50%;
  background: #fafaf7; border: 2px solid #1d4ed8;
  color: #1d4ed8; font-family: 'JetBrains Mono', monospace;
  font-size: 0.85em; font-weight: 600;
  display: flex; align-items: center; justify-content: center;
  z-index: 1;
}
ol.flow div { display: flex; flex-direction: column; padding-top: 4px; }
ol.flow b { font-size: 1em; color: #0a0a0f; font-weight: 600; }
ol.flow span { font-size: 0.85em; color: #6b7280; line-height: 1.4; margin-top: 1px; }
"""

JS = r"""
const slides = document.querySelectorAll('section');
const counter = document.getElementById('counter');
const progress = document.getElementById('progress');
let i = 0;
function show(n) {
  slides.forEach((s,k) => s.classList.toggle('active', k===n));
  counter.textContent = String(n+1).padStart(2,'0') + ' / ' + String(slides.length).padStart(2,'0');
  progress.style.width = ((n+1)/slides.length*100) + '%';
}
function next() { i = Math.min(i+1, slides.length-1); show(i); }
function prev() { i = Math.max(i-1, 0); show(i); }
show(0);
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') next();
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') prev();
  else if (e.key === 'Home') { i = 0; show(0); }
  else if (e.key === 'End') { i = slides.length-1; show(i); }
  else if (e.key === 'f' || e.key === 'F') document.getElementById('presentBtn').click();
  else if (e.key === 'Escape' && document.fullscreenElement) document.exitFullscreen();
});
document.getElementById('presentBtn').addEventListener('click', () => {
  const el = document.documentElement;
  if (el.requestFullscreen) el.requestFullscreen();
  else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
});
document.querySelector('.arrow.prev').addEventListener('click', prev);
document.querySelector('.arrow.next').addEventListener('click', next);
"""

HTML = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=1280, initial-scale=1"/>
<title>Detección de fraude — Martins · TT1 E3</title>
<style>{CSS}</style>
</head>
<body>
<div class="progress" id="progress"></div>
<button id="presentBtn" class="present-btn" title="Presentar (F)">Presentar</button>
<button class="arrow prev" title="Anterior (←)">‹</button>
<button class="arrow next" title="Siguiente (→)">›</button>
<div class="deck">
{''.join(S)}
</div>
<div class="nav"><span id="counter">01 / 01</span></div>
<script>{JS}</script>
</body>
</html>
"""

OUT.write_text(HTML, encoding="utf-8")
print(f"saved -> {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")
