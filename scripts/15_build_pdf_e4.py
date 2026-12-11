"""Construye el PDF del Trabajo Final de Especialización.

Lee los artefactos generados por los scripts 01–17 y arma el documento completo
(texto, tablas y figuras) con reportlab. No entrena ni recalcula nada.

Estructura (7 secciones):
  Resumen · Índice
  1. Introducción      1.1 contexto · 1.2 antecedentes · 1.3 contextualización
                       1.4 pregunta que guía el trabajo · 1.5 estructura
  2. Objetivos e Hipótesis
  3. Metodología       3.1 dataset · 3.2 familias de variables · 3.3 preprocesamiento
                       3.4 AED · 3.5 modelado · 3.6 hiperparámetros (Optuna)
                       3.7 selección de características · 3.8 métricas
  4. Resultados        4.1 comparativa · 4.2 aporte V* · 4.3 SHAP · 4.4 falsos
                       positivos (modelo sin V*, script 16) · 4.5 discusión
                       4.6 limitaciones y posibles mejoras
  5. Conclusión · 6. Bibliografía · 7. Anexos

Entradas: output/{results,experiment_v,shap_meta,shap_meta_nov}.json,
          output/shap_ranking.csv, plots/*.png, output/figs/*.png
Salida:   entregas/E4/E4-G3-MARTINS-STEVEN-2026.pdf
"""
from __future__ import annotations
import json
import csv
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                HRFlowable, Image, Table, TableStyle,
                                PageBreak, ListFlowable, ListItem, KeepTogether)
from reportlab.lib.enums import TA_LEFT, TA_JUSTIFY, TA_CENTER

ROOT  = Path(r"E:\Steven\Facultad\MAESTRIA\TT1")
PLOTS = ROOT / "plots"
FIGS  = ROOT / "output" / "figs"
OUT   = str(ROOT / "entregas" / "E4" / "E4-G3-MARTINS-STEVEN-2026.pdf")

REPO_URL = "https://github.com/stevennm/tt1-ieee-cis-fraud"

# ---------------------------------------------------------------- data --
with open(ROOT / "output" / "results.json", encoding="utf-8") as f:
    R = json.load(f)
with open(ROOT / "output" / "experiment_v.json", encoding="utf-8") as f:
    EV = json.load(f)
with open(ROOT / "output" / "shap_meta.json", encoding="utf-8") as f:
    SHAP_META = json.load(f)
# SHAP de falsos positivos sobre el modelo sin V* (script 16).
with open(ROOT / "output" / "shap_meta_nov.json", encoding="utf-8") as f:
    SHAP_META_NOV = json.load(f)

shap_top: list[dict] | None = None
SHAP_CSV = ROOT / "output" / "shap_ranking.csv"
if SHAP_CSV.exists():
    with open(SHAP_CSV, encoding="utf-8") as f:
        shap_top = list(csv.DictReader(f))[:15]

# ---------------------------------------------------------------- doc ---
doc = SimpleDocTemplate(OUT, pagesize=A4,
    leftMargin=2.2*cm, rightMargin=2.2*cm,
    topMargin=2.0*cm, bottomMargin=2.0*cm)
W = A4[0] - 4.4*cm

DARK   = colors.HexColor("#1A1A2E")
ACCENT = colors.HexColor("#0072B2")   # colorblind-safe azul (Okabe-Ito)
BLUE   = colors.HexColor("#0F3F7F")
GRAY   = colors.HexColor("#444444")
LIGHT  = colors.HexColor("#888888")
BLACK  = colors.black

title  = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18, leading=22,
                        textColor=BLACK, alignment=TA_CENTER, spaceAfter=4)
subtitle = ParagraphStyle("sub", fontName="Helvetica-Oblique", fontSize=11, leading=14,
                          textColor=GRAY, alignment=TA_CENTER, spaceAfter=14)
author = ParagraphStyle("author", fontName="Helvetica", fontSize=10, leading=12,
                        textColor=GRAY, alignment=TA_CENTER, spaceAfter=8)
cover_line = ParagraphStyle("cover", fontName="Helvetica", fontSize=11, leading=15,
                            textColor=GRAY, alignment=TA_CENTER, spaceAfter=2)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13, leading=16,
                    textColor=DARK, spaceBefore=10, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14,
                    textColor=DARK, spaceBefore=6, spaceAfter=2)
h3 = ParagraphStyle("h3", fontName="Helvetica-BoldOblique", fontSize=10, leading=13,
                    textColor=GRAY, spaceBefore=4, spaceAfter=1)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=13,
                      textColor=BLACK, alignment=TA_JUSTIFY, spaceAfter=3)
quest = ParagraphStyle("q", fontName="Helvetica-BoldOblique", fontSize=10, leading=13,
                       textColor=ACCENT, alignment=TA_JUSTIFY, spaceAfter=4)
caption = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8.5, leading=11,
                         textColor=LIGHT, alignment=TA_CENTER, spaceAfter=6)
ref = ParagraphStyle("ref", fontName="Helvetica", fontSize=9, leading=11.5,
                     textColor=BLACK, alignment=TA_JUSTIFY, leftIndent=14,
                     firstLineIndent=-14, spaceAfter=3)
bullet = ParagraphStyle("bul", fontName="Helvetica", fontSize=10, leading=13,
                        textColor=BLACK, alignment=TA_JUSTIFY,
                        leftIndent=16, bulletIndent=4, spaceAfter=2)
toc_l1 = ParagraphStyle("toc1", fontName="Helvetica-Bold", fontSize=10.5, leading=15,
                        textColor=DARK, leftIndent=0, spaceAfter=1)
toc_l2 = ParagraphStyle("toc2", fontName="Helvetica", fontSize=10, leading=13.5,
                        textColor=GRAY, leftIndent=18, spaceAfter=0)


def img(path, width_cm, base=PLOTS):
    p = base / path
    from PIL import Image as PILI
    w_px, h_px = PILI.open(p).size
    w = width_cm * cm
    h = w * h_px / w_px
    return Image(str(p), width=w, height=h)


def bullets(items):
    flows = [ListItem(Paragraph(t, bullet), leftIndent=14) for t in items]
    return ListFlowable(flows, bulletType="bullet", start="•",
                        bulletFontName="Helvetica-Bold",
                        bulletFontSize=10, bulletColor=ACCENT,
                        leftIndent=14, bulletOffsetY=-1)


def dec(x, n=3, sign=False):
    """Formatea un número con coma decimal (convención castellana)."""
    fmt = f"{{:{'+' if sign else ''}.{n}f}}"
    return fmt.format(x).replace(".", ",")


def styled_table(rows, col_widths=None, highlight_last=False):
    t = Table(rows, hAlign="LEFT", colWidths=col_widths)
    style = [
        ("BACKGROUND", (0,0), (-1,0), DARK),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("ALIGN", (1,0), (-1,-1), "CENTER"),
        ("GRID", (0,0), (-1,-1), 0.4, GRAY),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("TOPPADDING", (0,0), (-1,-1), 4),
    ]
    if highlight_last:
        style += [("FONTNAME", (0,-1), (-1,-1), "Helvetica-Bold"),
                  ("BACKGROUND", (0,-1), (-1,-1), colors.HexColor("#fef3c7"))]
    t.setStyle(TableStyle(style))
    return t


def metrics_table():
    head = ["Modelo", "PR-AUC", "ROC-AUC", "F1 (umbral 0,5)"]
    rows = [head]
    for m, label in [("logreg", "Logística"), ("rf", "Random Forest"),
                     ("xgboost", "XGBoost"), ("lightgbm", "LightGBM")]:
        s = R["models"][m]["summary"]
        rows.append([
            label,
            f"{dec(s['pr_auc']['mean'])} ± {dec(s['pr_auc']['std'])}",
            f"{dec(s['roc_auc']['mean'])} ± {dec(s['roc_auc']['std'])}",
            f"{dec(s['f1']['mean'])} ± {dec(s['f1']['std'])}",
        ])
    return styled_table(rows)


def vstar_table():
    head = ["Variante", "N.° var.", "PR-AUC", "ROC", "F1 (umbral 0,5)"]
    rows = [head]
    for tag, label in [("with_v", "con V*"), ("without_v", "sin V*")]:
        s = EV["experiments"][tag]["summary"]
        rows.append([
            label,
            str(EV["experiments"][tag]["n_features"]),
            dec(s['pr_auc']['mean'], 4),
            dec(s['roc_auc']['mean'], 4),
            dec(s['f1']['mean']),
        ])
    delta = EV.get("delta_with_minus_without", {})
    rows.append(["Δ (con − sin)", "+339",
                 dec(delta.get('pr_auc', 0), 4, sign=True),
                 dec(delta.get('roc_auc', 0), 4, sign=True),
                 dec(delta.get('f1', 0), 3, sign=True)])
    return styled_table(rows, highlight_last=True)


def shap_table():
    rows = [["#", "Variable", "|SHAP| medio"]]
    for i, r in enumerate(shap_top, 1):
        rows.append([str(i), r["feature"], dec(float(r["mean_abs_shap"]), 4)])
    t = Table(rows, hAlign="LEFT", colWidths=[1*cm, 6*cm, 4*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), DARK),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("ALIGN", (0,0), (0,-1), "CENTER"),
        ("ALIGN", (2,0), (2,-1), "RIGHT"),
        ("GRID", (0,0), (-1,-1), 0.4, GRAY),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING", (0,0), (-1,-1), 3),
    ]))
    return t


def c_features_table():
    """Tabla con las familias de variables del dataset y su significado documentado."""
    rows = [
        ["Familia", "Descripción"],
        ["TransactionAmt", "Monto de la transacción."],
        ["TransactionDT", "Delta de tiempo (segundos) desde un origen fijo."],
        ["ProductCD", "Código del producto ofrecido (C, H, R, S, W)."],
        ["card1–card6", "Componentes anonimizados del BIN de la tarjeta (emisor, tipo, marca, etc.)."],
        ["addr1, addr2", "Dirección asociada a la tarjeta / facturación."],
        ["dist1, dist2", "Distancias asociadas a la transacción."],
        ["P_emaildomain, R_emaildomain", "Dominio de email del comprador (P) y del receptor (R)."],
        ["C1–C14", "Conteos de entidades relacionadas con la tarjeta; Vesta no publica su descripción exacta."],
        ["M1–M9", "Coincidencias booleanas entre atributos de la transacción."],
        ["identity (DeviceType, DeviceInfo, id_*)", "Metadatos del dispositivo y de la sesión; presentes en el 23,8 % de las transacciones."],
        ["V1–V339", "Variables de ingeniería propietaria de Vesta, anónimas y agrupadas por patrón de valores ausentes."],
    ]
    cell_style = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5,
                                leading=11, textColor=BLACK, alignment=TA_LEFT)
    wrapped = [rows[0]] + [[Paragraph(str(c), cell_style) for c in r] for r in rows[1:]]
    t = Table(wrapped, hAlign="LEFT", colWidths=[4.8*cm, 11.6*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), DARK),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,0), 9),
        ("ALIGN", (0,0), (0,-1), "LEFT"),
        ("ALIGN", (1,0), (1,-1), "LEFT"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("GRID", (0,0), (-1,-1), 0.4, GRAY),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING", (0,0), (-1,-1), 3),
    ]))
    return t


def versions_table():
    rows = [
        ["Componente", "Versión"],
        ["Python", "3.13.9"],
        ["uv (gestor)", "0.4+"],
        ["pandas", "3.0.3"],
        ["numpy", "2.5.1"],
        ["scikit-learn", "1.9.0"],
        ["xgboost", "3.3.0"],
        ["lightgbm", "4.6.0"],
        ["shap", "0.46.0"],
        ["optuna", "4.9.0"],
        ["matplotlib", "3.11.0"],
        ["seaborn", "0.13.2"],
        ["reportlab", "5.0.0"],
    ]
    t = Table(rows, hAlign="LEFT", colWidths=[5*cm, 4*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), DARK),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("ALIGN", (1,0), (1,-1), "CENTER"),
        ("GRID", (0,0), (-1,-1), 0.4, GRAY),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING", (0,0), (-1,-1), 3),
    ]))
    return t


# ================================================================ story ==
story = []

# --------------------------------------------------------------- COVER --
# Carátula institucional de Trabajo Final de Especialización.
story.append(Spacer(1, 1.5*cm))
story.append(Paragraph("<b>Universidad de Buenos Aires</b>", cover_line))
story.append(Paragraph("Facultad de Ciencias Exactas y Naturales", cover_line))
story.append(Paragraph(
    "Maestría en Explotación de Datos y Descubrimiento del Conocimiento", cover_line))
story.append(Spacer(1, 4.0*cm))
story.append(Paragraph(
    "Detección de fraude transaccional en marketplaces:<br/>"
    "un enfoque basado en aprendizaje supervisado", title))
story.append(Spacer(1, 0.3*cm))
story.append(HRFlowable(width=W, thickness=1.2, color=ACCENT, spaceAfter=16))
story.append(Paragraph("Trabajo Final de Especialización", subtitle))
story.append(Spacer(1, 4.0*cm))
story.append(Paragraph("<b>Steven Martins</b>", cover_line))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph("Buenos Aires, 2026", cover_line))
story.append(PageBreak())

# -------------------------------------------------------------- RESUMEN ---
story.append(Paragraph("Resumen", h1))
story.append(HRFlowable(width=W, thickness=0.5, color=GRAY, spaceAfter=6))
story.append(Paragraph(
    "Los sistemas de detección de fraude en pagos digitales se entrenan cada vez más sobre "
    "variables propietarias cuyo significado el proveedor no publica. Las soluciones "
    "difundidas sobre el dataset IEEE-CIS Fraud Detection incorporan ese bloque anónimo "
    "completo y reportan métricas globales, sin separar cuánto del desempeño proviene de "
    "él y cuánto de las variables interpretables del dominio financiero. Este trabajo "
    "mide esa separación sobre 590.540 transacciones etiquetadas, con una prevalencia de "
    "fraude del 3,50 %. Se comparan cuatro modelos supervisados (regresión logística, "
    "Random Forest, XGBoost y LightGBM) por validación cruzada estratificada, usando el "
    "área bajo la curva de precisión-exhaustividad como métrica principal. LightGBM "
    "resulta el mejor, con PR-AUC de 0,775 y ROC-AUC de 0,962. Sobre ese modelo se montó "
    "un experimento ablativo: se entrena el mismo algoritmo, con idénticos hiperparámetros "
    "y particiones, primero sobre las 390 variables disponibles y después sobre las 51 "
    "interpretables. La diferencia es de +0,0108 de PR-AUC, del orden del desvío entre "
    "particiones, de modo que las 339 variables anónimas resultan prácticamente "
    "prescindibles. El análisis con valores SHAP parece contradecir ese resultado, porque "
    "una variable anónima aparece tercera en el ranking global; el trabajo muestra que "
    "ambas mediciones no preguntan lo mismo y que, cuando hay redundancia, solo la "
    "ablación distingue lo que el modelo usa de lo que necesita. En términos prácticos, un "
    "modelo con un séptimo de las variables, todas explicables, rinde igual que el "
    "pipeline completo.", body))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph(
    "<b>Palabras clave:</b> detección de fraude, aprendizaje supervisado, desbalance de "
    "clases, interpretabilidad, SHAP, selección de variables, LightGBM.", body))
story.append(PageBreak())

# --------------------------------------------------------------- ÍNDICE ---
story.append(Paragraph("Índice", h1))
story.append(HRFlowable(width=W, thickness=0.5, color=GRAY, spaceAfter=6))
toc = [
    ("1. Introducción",
        ["1.1  Contexto y motivación científica",
         "1.2  Pregunta que guía el trabajo",
         "1.3  Estructura del documento"]),
    ("2. Marco teórico",
        ["2.1  Antecedentes en detección de fraude con tarjetas de crédito",
         "2.2  Contextualización del trabajo actual"]),
    ("2. Objetivos e Hipótesis",
        ["3.1  Objetivo general y objetivos específicos",
         "3.2  Hipótesis de trabajo"]),
    ("3. Metodología",
        ["4.1  Descripción del dataset IEEE-CIS Fraud Detection",
         "4.2  Familias de variables",
         "4.3  Preprocesamiento y limpieza",
         "4.4  Análisis exploratorio de datos",
         "4.5  Técnicas de análisis y modelado",
         "4.6  Selección de hiperparámetros",
         "4.7  Selección de características",
         "4.8  Métricas de evaluación"]),
    ("4. Resultados y discusión",
        ["5.1  Comparativa de modelos",
         "5.2  Aporte de las variables V*",
         "5.3  Interpretabilidad: ranking SHAP",
         "5.4  Análisis de falsos positivos",
         "5.5  Discusión",
         "5.6  Limitaciones y posibles mejoras"]),
    ("5. Conclusión",
        ["6.1  Resumen de hallazgos principales",
         "6.2  Relación con los objetivos",
         "6.3  Recomendaciones para futuros trabajos"]),
    ("6. Bibliografía", []),
    ("7. Anexos",
        ["8.1  Repositorio de código y reproducibilidad",
         "8.2  Versiones del software utilizado"]),
]
for sec, subs in toc:
    story.append(Paragraph(sec, toc_l1))
    for s in subs:
        story.append(Paragraph(s, toc_l2))
story.append(PageBreak())

# --------------------------------------------------------------- 1. INTRO --
story.append(Paragraph("1. Introducción", h1))

story.append(Paragraph("1.1 Contexto y motivación científica", h2))
story.append(Paragraph(
    "El fraude en pagos digitales genera pérdidas crecientes: según el informe de "
    "Juniper Research (2023), las pérdidas globales por fraude en comercio electrónico "
    "superaron los USD 48.000 millones en 2023, con proyecciones que exceden los USD 107.000 "
    "millones para 2029. En marketplaces el problema es particularmente complejo: las señales "
    "relevantes son heterogéneas (dispositivo, comportamiento histórico, datos de tarjeta), "
    "las etiquetas fraudulentas son escasas frente al volumen de transacciones legítimas, "
    "y el fenómeno es adversarial: los patrones cambian en meses, lo que hace que la "
    "interpretabilidad del modelo importe tanto como su desempeño bruto (Dal Pozzolo et al., "
    "2015; Bhattacharyya et al., 2011).", body))
story.append(Paragraph(
    "Este trabajo utiliza el dataset IEEE-CIS Fraud Detection publicado por Vesta Corporation "
    "(IEEE-CIS &amp; Vesta, 2019), con 590.540 transacciones etiquetadas y una tasa de "
    "fraude del 3,50 %. El dataset es representativo de un entorno productivo real: "
    "desbalance severo, gran cantidad de variables anónimas (V1–V339) sin descripción "
    "semántica y una tabla auxiliar de <i>identity</i> que solo cubre el 23,8 % de las "
    "transacciones. Es, por lo tanto, un escenario adecuado para interrogar no solo si un "
    "modelo puede detectar fraude, sino de dónde proviene su capacidad predictiva.", body))

story.append(Paragraph("1.2 Antecedentes en detección de fraude con tarjetas de crédito", h2))
story.append(Paragraph(
    "La detección automática de fraude con tarjetas de crédito es un campo maduro dentro "
    "de la minería de datos. Los trabajos que se reseñan a continuación se eligieron "
    "porque cada uno fundamenta una decisión concreta de este trabajo: la familia de "
    "modelos que se evalúa, la métrica con que se los compara y el criterio con que se "
    "interpretan sus variables.", body))
story.append(Paragraph(
    "Bhattacharyya et al. (2011) compararon regresión logística, redes neuronales y "
    "árboles de decisión sobre datos reales de una entidad financiera internacional, y "
    "midieron además el efecto del submuestreo de la clase mayoritaria. Encontraron que "
    "los ensambles basados en árboles superan a los modelos lineales en este dominio, y "
    "que la ventaja crece a medida que aumenta la cantidad de variables derivadas del "
    "comportamiento del titular: esas variables se relacionan con la etiqueta de manera "
    "no lineal y con interacciones fuertes, que un modelo lineal no captura. Por eso aquí "
    "se incluyen Random Forest y dos algoritmos de <i>gradient boosting</i>, y la "
    "regresión logística se conserva solo como línea base. Chen y Guestrin (2016) y Ke et "
    "al. (2017) mostraron después que el <i>boosting</i> regularizado sobre histogramas "
    "mantiene esa ventaja a escala de millones de filas y cientos de columnas, lo que "
    "explica que XGBoost y LightGBM se hayan vuelto la opción práctica en fraude "
    "transaccional.", body))
story.append(Paragraph(
    "La segunda decisión es la métrica. Dal Pozzolo et al. (2015) señalan que la curva ROC "
    "es insensible a la proporción de clases: la tasa de falsos positivos se normaliza por "
    "el total de negativos, que bajo desbalance extremo es enorme, de modo que un "
    "clasificador puede exhibir un ROC-AUC alto mientras la mayoría de sus alertas son "
    "falsas. El área operativa percibe ese problema de inmediato; la métrica no lo "
    "refleja. La curva de <i>precision-recall</i> sí depende de la prevalencia y penaliza "
    "esa situación, y de ahí que los autores propongan la PR-AUC como criterio primario. "
    "El mismo trabajo muestra que el submuestreo, recurso habitual contra el desbalance, "
    "distorsiona las probabilidades predichas y obliga a recalibrarlas. Este trabajo "
    "adopta ambas recomendaciones: PR-AUC como métrica principal, y reponderación de la "
    "clase positiva en lugar de remuestreo.", body))
story.append(Paragraph(
    "Queda la cuestión de qué variables importan. Hay bastante acuerdo en que el poder "
    "predictivo no está en la transacción aislada sino en su relación con el historial de "
    "la tarjeta. Whitrow et al. (2009) agregaron la actividad de cada tarjeta en ventanas "
    "temporales —cantidad de operaciones, monto acumulado, comercios distintos en las "
    "últimas horas o días— y mejoraron la detección respecto de usar los atributos crudos "
    "de la operación. Bahnsen et al. (2016) extendieron esa idea con variables periódicas "
    "que capturan el horario habitual de consumo del titular. La literatura sobre comercio "
    "electrónico suma a esa lista el monto, el emisor de la tarjeta, la dirección de "
    "facturación, el dominio del correo del comprador y los metadatos del dispositivo. "
    "Todas son variables interpretables del dominio financiero, no representaciones "
    "latentes. Para ordenarlas por importancia se usan aquí los valores SHAP de Lundberg y "
    "Lee (2017), que estiman la contribución marginal de cada variable a la predicción con "
    "garantías de consistencia que las importancias clásicas de árboles no ofrecen, y que "
    "se han vuelto el instrumento habitual para explicar modelos de árboles en "
    "aplicaciones sensibles.", body))
story.append(Paragraph(
    "Sobre ese fondo aparece el problema que motiva este trabajo. El dataset IEEE-CIS suma "
    "a las variables interpretables 339 columnas anónimas de ingeniería propietaria "
    "(V1–V339), sobre las que Vesta no publica descripción semántica alguna. Las "
    "soluciones difundidas sobre el dataset las incorporan en bloque y reportan métricas "
    "globales, sin separar cuánto del desempeño proviene de ellas y cuánto de las "
    "variables del dominio. La omisión importa en el mismo terreno donde la literatura "
    "reseñada pone el acento, el de la interpretabilidad: sin esa medición no hay cómo "
    "decidir si un despliegue productivo necesita sostener 339 columnas opacas o puede "
    "prescindir de ellas.", body))
story.append(Paragraph("1.3 Contextualización del trabajo actual", h2))
story.append(Paragraph(
    "El trabajo se organiza sobre esa omisión. Una parte del pipeline (ingesta, "
    "codificación de categóricas, entrenamiento de un ensamble de árboles, evaluación con "
    "PR-AUC, interpretación con SHAP) repite lo que la literatura ya tiene consolidado. "
    "No es original, y no pretende serlo: cumple la función de control, porque si los "
    "resultados que arroja son comparables con lo publicado, entonces lo que se mida "
    "después no puede atribuirse a un pipeline mal armado.", body))
story.append(Paragraph(
    "Lo que sí es propio es el experimento ablativo. Consiste en entrenar el mismo modelo, "
    "con idénticas particiones e hiperparámetros, sobre dos conjuntos de variables, el "
    "completo y el restringido a las 51 interpretables del dominio, y medir la diferencia "
    "de PR-AUC. Al mantener todo lo demás fijo, esa diferencia solo puede atribuirse al "
    "bloque anónimo. El segundo elemento del diseño es comparar ese resultado contra el "
    "ranking SHAP del modelo completo: son dos mediciones que no responden lo mismo, y en "
    "este dataset dan lecturas que a primera vista se contradicen. La sección 4.3 vuelve "
    "sobre ese punto.", body))
story.append(Paragraph(
    "Cualquiera sea el resultado, sirve para decidir algo. Si el bloque anónimo resulta "
    "prescindible, un sistema en producción puede entrenarse con un orden de magnitud "
    "menos de variables, todas explicables ante un área de cumplimiento normativo. Si "
    "resulta necesario, queda medido cuánto cuesta la interpretabilidad en este dominio, "
    "que es un dato que hoy no está en la literatura sobre el dataset.", body))

# ---------------------------------------------------------- 1.4 PREG --
story.append(Paragraph("1.4 Pregunta que guía el trabajo", h2))
story.append(Paragraph(
    "De ese contexto se desprende el interrogante que organiza el presente trabajo:", body))
story.append(Paragraph(
    "¿Se puede predecir fraude a partir de las características transaccionales, y qué "
    "variables tienen mayor poder predictivo?", quest))
story.append(Paragraph(
    "Las dos partes de la pregunta exigen evidencias distintas. Para la primera alcanza "
    "con construir modelos y evaluarlos bajo una métrica apropiada al desbalance. La "
    "segunda es la que da sentido al diseño, porque en este dataset conviven variables del "
    "dominio financiero con 339 columnas sobre las que no hay descripción publicada. "
    "Responderla obliga a separar las variables que el modelo aprovecha de las que "
    "realmente le hacen falta, que no son el mismo conjunto. Las secciones 4.2 y 4.3 "
    "aportan cada una su medición.", body))

story.append(Paragraph("1.5 Estructura del documento", h2))
story.append(Paragraph(
    "El documento se organiza en siete secciones. La sección 1, la presente, "
    "introduce el tema: el contexto y la motivación del problema, los antecedentes en "
    "detección de fraude con tarjetas de crédito, el vacío que este trabajo aborda y la "
    "pregunta que lo guía. La sección 2 declara los objetivos y las hipótesis que "
    "se desprenden de ese planteo. La sección 3 describe la metodología: los datos, "
    "el preprocesamiento, el análisis exploratorio, las técnicas de modelado, la selección "
    "de hiperparámetros y de características, y las métricas de evaluación. La "
    "sección 4 presenta los resultados obtenidos, discute su relevancia frente a la "
    "literatura y enumera las limitaciones del trabajo. La sección 5 resume los "
    "hallazgos, los relaciona con los objetivos y ofrece recomendaciones para trabajos "
    "futuros. Las secciones 6 y 7 contienen la bibliografía y los anexos, con el "
    "enlace al repositorio de código y las versiones exactas del software utilizado.", body))

# ---------------------------------------------------------- 2. OBJ --
story.append(Paragraph("2. Objetivos e Hipótesis", h1))
story.append(Paragraph("2.1 Objetivo general y objetivos específicos", h2))
story.append(Paragraph("<b>Objetivo general.</b>", h3))
story.append(Paragraph(
    "Determinar, sobre el dataset IEEE-CIS Fraud Detection, en qué medida es posible "
    "predecir si una transacción de pago digital es fraudulenta a partir de sus "
    "características transaccionales y contextuales, y cuáles de esas variables concentran "
    "la mayor parte del poder predictivo. El objetivo se persigue construyendo y evaluando "
    "un pipeline reproducible de detección de fraude que permita responder ambas preguntas "
    "de manera cuantitativa e interpretable.", body))
story.append(Paragraph("<b>Objetivos específicos.</b>", h3))
story.append(bullets([
    "Comparar cuatro familias de modelos supervisados (regresión logística, Random Forest, "
    "XGBoost y LightGBM) sobre el mismo pipeline de preprocesamiento y con validación "
    "cruzada estratificada.",
    "Cuantificar el aporte marginal de las 339 variables anónimas V* mediante un "
    "experimento con/sin V* sobre el modelo más competitivo.",
    "Identificar las variables más importantes con un análisis global de SHAP y "
    "comparar el ranking contra el resultado del experimento anterior.",
    "Analizar los falsos positivos del mejor modelo para caracterizar qué señales "
    "confunden al clasificador.",
]))
story.append(Paragraph("2.2 Hipótesis de trabajo", h2))
story.append(bullets([
    "<b>H1.</b> Los modelos basados en árboles de decisión superan a la regresión "
    "logística en PR-AUC bajo desbalance severo (Bhattacharyya et al., 2011).",
    "<b>H2.</b> El <i>gradient boosting</i> supera al <i>bagging</i> (Random Forest) sobre este "
    "dataset, dado el tamaño y la cantidad de variables.",
    "<b>H3.</b> Las 339 variables V* anónimas aportan una fracción significativa "
    "del poder predictivo por sobre las 51 variables interpretables del dominio.",
]))
story.append(Paragraph(
    "H1 y H2 se apoyan en el consenso de la literatura descrito en la sección 1.2. H3, en "
    "cambio, formaliza el supuesto implícito en las soluciones publicadas sobre este "
    "dataset, que incorporan el bloque anónimo completo sin medir su aporte marginal. "
    "Las tres se contrastan empíricamente en la sección 4.", body))

# ---------------------------------------------------------- 4. METOD --
story.append(Paragraph("3. Metodología", h1))

story.append(Paragraph("3.1 Descripción del dataset IEEE-CIS Fraud Detection", h2))
story.append(Paragraph(
    "Los datos provienen del conjunto IEEE-CIS Fraud Detection, publicado en 2019 por "
    "Vesta Corporation junto con la IEEE Computational Intelligence Society (IEEE-CIS "
    "&amp; Vesta, 2019). Vesta es un procesador de pagos que opera transacciones de "
    "comercio electrónico en tiempo real; el conjunto corresponde a operaciones reales "
    "de su plataforma, anonimizadas antes de la publicación. Cada registro representa "
    "un intento de pago, y la etiqueta indica si esa operación fue posteriormente "
    "reportada como fraudulenta. La etiqueta se asigna a la transacción reportada y "
    "también a las operaciones asociadas a la misma cuenta o tarjeta posteriores al "
    "reporte, criterio que la propia documentación del dataset explicita y que conviene "
    "tener presente al interpretar los resultados.", body))
story.append(Paragraph(
    "El conjunto de entrenamiento, que es el único con etiquetas y por lo tanto el único "
    "utilizado en este trabajo, contiene 590.540 transacciones. De ellas, "
    "20.663 son fraudulentas, lo que equivale a una prevalencia del "
    "3,50 %: por cada operación fraudulenta hay aproximadamente 27,6 legítimas. "
    "Ese desbalance es la característica dominante del problema y condiciona todas las "
    "decisiones metodológicas que siguen: la métrica de evaluación, el esquema de "
    "validación y el tratamiento del peso de la clase minoritaria.", body))
story.append(Paragraph(
    "La información llega repartida en dos tablas. La tabla de transacciones "
    "aporta 393 columnas y cubre la totalidad de los registros: contiene el monto de la "
    "operación, una marca temporal expresada como segundos transcurridos desde un origen "
    "fijo no divulgado, el tipo de producto adquirido, los atributos anonimizados de la "
    "tarjeta utilizada, la dirección de facturación, dos medidas de distancia, los "
    "dominios de correo del comprador y del receptor, un conjunto de contadores y un "
    "conjunto de verificaciones booleanas, más el bloque anónimo de 339 columnas de "
    "ingeniería propietaria de Vesta. La tabla de identidad aporta 40 columnas "
    "adicionales con metadatos de la sesión y del dispositivo desde el cual se originó "
    "la operación. El archivo de identidad trae 144.233 filas, pero tras la unión solo "
    "140.810 transacciones del conjunto quedan con ese registro asociado, es decir el "
    "23,8 % del total. Ambas tablas se vinculan por el identificador de "
    "transacción mediante una unión por izquierda, de modo que las operaciones sin "
    "registro de identidad conservan su fila con esas columnas vacías. La ausencia de "
    "identidad no es un defecto de los datos sino un rasgo del fenómeno —no toda "
    "transacción llega con metadatos de sesión— y, como muestra la sección 3.4, esa "
    "ausencia es en sí misma informativa.", body))
story.append(Paragraph(
    "Tras la unión, el conjunto de trabajo tiene 390 columnas predictoras, "
    "agrupables en tres familias por su grado de interpretabilidad: 51 variables "
    "interpretables del dominio financiero, 13 variables de identidad y dispositivo, y "
    "339 variables anónimas. La sección siguiente describe cada familia en detalle.", body))

story.append(Paragraph("3.2 Familias de variables", h2))
story.append(Paragraph(
    "Como el trabajo se apoya en la distinción entre variables interpretables y anónimas, "
    "conviene fijar el significado de cada familia antes de analizar los datos. El primer "
    "grupo, el interpretable, reúne las variables cuyo significado el proveedor "
    "documenta: el monto de la operación; la marca temporal; el código de producto, que "
    "identifica el tipo de bien o servicio adquirido y toma cinco valores posibles; seis "
    "atributos derivados del número de la tarjeta, que codifican de forma anonimizada el "
    "banco emisor, el tipo de tarjeta (crédito o débito) y la marca; dos campos de "
    "dirección de facturación; dos medidas de distancia asociadas a la operación; y los "
    "dominios de correo electrónico del comprador y del receptor.", body))
story.append(Paragraph(
    "Dentro de ese mismo grupo hay dos subfamilias que merecen mención aparte porque "
    "dominan los resultados de la sección 4. Los contadores, catorce columnas, "
    "registran cuántas entidades distintas están asociadas a la tarjeta o a la cuenta —por "
    "ejemplo, cuántas direcciones diferentes se vincularon al mismo número de tarjeta, o "
    "cuántos intentos previos se registraron—; Vesta documenta su naturaleza de conteo "
    "pero no publica a qué entidad corresponde cada uno individualmente. Son, en esencia, "
    "las variables de agregación por tarjeta que la literatura citada en la sección 1.2 "
    "identifica como las más predictivas. Las verificaciones, nueve columnas "
    "booleanas, indican si ciertos atributos de la operación coinciden entre sí, como el "
    "nombre del titular frente a la dirección de facturación.", body))
story.append(Paragraph(
    "El segundo grupo, el de identidad, proviene de la tabla auxiliar y describe el "
    "dispositivo y la sesión: tipo de dispositivo, descripción del sistema o navegador y "
    "una serie de identificadores de red y de configuración. El tercer grupo, el "
    "anónimo, son las 339 columnas de ingeniería propietaria de Vesta: variables "
    "construidas por el proveedor sobre las que no se publica descripción semántica ni "
    "fórmula de cálculo. Solo se sabe que representan agregaciones y relaciones entre "
    "entidades. La Tabla 1 resume las familias con la nomenclatura original del dataset, "
    "necesaria para poder referirse a variables puntuales en la sección de resultados.", body))
story.append(c_features_table())
story.append(Paragraph(
    "<b>Tabla 1.</b> Familias de variables del dataset IEEE-CIS Fraud Detection y su "
    "significado documentado.", caption))

story.append(Paragraph("3.3 Preprocesamiento y limpieza", h2))
story.append(Paragraph(
    "El preprocesamiento se mantuvo deliberadamente mínimo, para que las diferencias entre "
    "modelos y entre conjuntos de variables no queden confundidas con el efecto de "
    "transformaciones intermedias. Los valores ausentes se preservan sin imputar "
    "para los tres modelos basados en árboles, que en sus versiones actuales aprenden una "
    "dirección de ramificación específica para el valor faltante y, por lo tanto, pueden "
    "explotar la ausencia como señal. Esta decisión es relevante para interpretar los "
    "resultados: en este dataset la ausencia no es aleatoria —la tabla de identidad falta "
    "en tres de cada cuatro operaciones, y los bloques anónimos faltan en patrones "
    "regulares— y descartarla mediante imputación destruye información. Solo para la "
    "regresión logística, que no admite valores faltantes, se imputa por la mediana de "
    "cada columna y luego se estandarizan todas las variables a media cero y desvío "
    "unitario, requisito del solver utilizado.", body))
story.append(Paragraph(
    "Las 27 variables categóricas del conjunto (código de producto, atributos de "
    "tarjeta, dominios de correo, verificaciones y metadatos de dispositivo) presentan "
    "cardinalidades muy altas: los atributos de tarjeta superan las diez mil categorías "
    "distintas. Una codificación binaria por categoría multiplicaría el ancho de la "
    "matriz por varios órdenes de magnitud y resultaría inviable en memoria, de modo que "
    "se aplica codificación por frecuencia: cada categoría se reemplaza por la "
    "cantidad de veces que aparece en el conjunto. La transformación conserva una noción "
    "útil, la de que lo raro es sospechoso, sin introducir dimensionalidad adicional y sin filtrar "
    "información de la etiqueta, a diferencia de la codificación por media de destino.", body))
story.append(Paragraph(
    "Finalmente, no se eliminan registros duplicados. Dos operaciones con los mismos "
    "valores pueden corresponder a compras legítimas repetidas del mismo titular, y "
    "descartarlas sesgaría la distribución. Tampoco se eliminan columnas con alta "
    "proporción de faltantes, por la razón ya expuesta: en este problema, el patrón de "
    "ausencia es parte de la señal.", body))

story.append(Paragraph("3.4 Análisis exploratorio de datos", h2))
story.append(Paragraph(
    "El análisis exploratorio se limita acá a lo que justifica alguna decisión "
    "metodológica posterior. La Figura 1 muestra el desbalance entre clases, que es lo que "
    "lleva a usar PR-AUC como métrica principal y a reponderar la clase positiva según se "
    "describe en la sección 3.5.", body))
story.append(img("01_class_balance.png", 12.0))
story.append(Paragraph(
    "<b>Figura 1.</b> Distribución de clases en el dataset. La clase minoritaria "
    "(fraude) representa el 3,50 % de las transacciones. El desbalance resultante es el "
    "que dicta la estrategia de evaluación y de muestreo.", caption))
story.append(Paragraph(
    "La Figura 2 examina la estructura interna del bloque anónimo. Las 339 columnas no "
    "faltan de manera independiente: comparten patrones de ausencia, de modo que grupos "
    "enteros de columnas están presentes o ausentes a la vez. Agrupándolas por patrón "
    "idéntico de faltantes quedan doce bloques, que la figura identifica por su cantidad "
    "de columnas y su rango de nombres. El eje horizontal indica el porcentaje promedio de "
    "valores ausentes dentro de cada bloque. Los colores son una convención visual del "
    "gráfico, no una categoría del dataset: codifican ese mismo porcentaje en tres tramos "
    "(por encima del 50 %, entre 20 % y 50 %, y por debajo del 20 %), y la línea vertical "
    "punteada marca el 50 %. Los cortes se eligieron solo para hacer legible la separación "
    "entre bloques mayoritariamente ausentes y mayoritariamente presentes, y ninguna "
    "decisión metodológica depende de su valor exacto.", body))
story.append(img("09_v_missing_blocks.png", 11.5))
story.append(Paragraph(
    "<b>Figura 2.</b> Los doce bloques de variables anónimas agrupados por patrón de "
    "valores ausentes. Cada barra corresponde a un conjunto de columnas que comparten el "
    "mismo patrón; el color codifica el porcentaje promedio de ausencia en tres tramos "
    "(más de 50 %, entre 20 % y 50 %, menos de 20 %) y la línea punteada marca el 50 %.",
    caption))
story.append(Paragraph(
    "Lo que interesa de la figura es cómo se reparten los bloques. Cinco de ellos, que "
    "reúnen 159 columnas, faltan en más del 75 % de las operaciones; otros cinco están "
    "casi siempre presentes, con ausencias por debajo del 15 % y dos de ellos —los dos "
    "mayores, de 54 y 32 columnas— prácticamente completos. Solo dos bloques quedan en "
    "posiciones intermedias, alrededor del 28 % y del 47 %. Es decir que la ausencia no se "
    "distribuye al azar sobre las 339 columnas sino que las ordena en unos pocos regímenes "
    "de cobertura, lo que hace pensar que se trata de familias de variables derivadas de "
    "las mismas fuentes y, por lo tanto, redundantes entre sí. De ahí sale el experimento "
    "ablativo de la sección 4.2.", body))
story.append(Paragraph(
    "Las Figuras 3 y 4 recogen dos señales que volverán a aparecer en el análisis SHAP de "
    "la sección 4.3. Una es que el tipo de producto discrimina con fuerza: la categoría C "
    "concentra una tasa de fraude del 11,7 %, más de tres veces la tasa general, mientras "
    "que la categoría de mayor volumen se queda en 2,0 %. La otra es que la presencia "
    "misma del registro de identidad resulta discriminante: aparece en el 54,3 % de las "
    "transacciones fraudulentas y en apenas el 22,7 % de las legítimas. Este segundo dato "
    "respalda la decisión de preservar los valores ausentes en lugar de imputarlos, porque "
    "la ausencia dice algo sobre la etiqueta.", body))
story.append(img("04_fraud_by_product.png", 11.5))
story.append(Paragraph(
    "<b>Figura 3.</b> Tasa de fraude por categoría de producto. La categoría C "
    "presenta un 11,7 % de fraude, tres veces la tasa base del dataset.", caption))
story.append(img("06_identity_coverage.png", 11.5))
story.append(Paragraph(
    "<b>Figura 4.</b> Cobertura de la tabla de identidad por clase. La presencia de "
    "identidad es más frecuente en fraudes (54,3 %) que en transacciones legítimas "
    "(22,7 %): la mera existencia del registro ya constituye señal predictiva.", caption))

story.append(Paragraph("3.5 Técnicas de análisis y modelado", h2))
story.append(Paragraph(
    "Se evalúan cuatro modelos supervisados, elegidos para cubrir el espectro que la "
    "literatura de la sección 1.2 identifica como relevante. La regresión logística "
    "funciona como referencia lineal (Pedregosa et al., 2011): se entrena con el solver "
    "<i>saga</i>, apto para matrices grandes, sobre los datos imputados y estandarizados. "
    "El Random Forest representa la familia de ensambles por promediado de árboles "
    "profundos entrenados sobre remuestreos, con 150 árboles y profundidad máxima 18. "
    "XGBoost (Chen &amp; Guestrin, 2016) aporta el <i>gradient boosting</i> "
    "regularizado, con 400 árboles, profundidad máxima 8 y tasa de aprendizaje 0,05. "
    "LightGBM (Ke et al., 2017) representa la variante de <i>boosting</i> basada en "
    "histogramas y crecimiento por hojas, con 400 árboles, un máximo de 128 hojas por "
    "árbol y la misma tasa de aprendizaje.", body))
story.append(Paragraph(
    "El desbalance se maneja reponderando la clase minoritaria en la función de "
    "pérdida, no alterando la muestra. En los dos algoritmos de <i>boosting</i> esto se "
    "expresa mediante un factor que multiplica el peso de los casos positivos y se define "
    "como el cociente entre la cantidad de transacciones legítimas y la cantidad de "
    "fraudulentas; en este dataset ese cociente vale 27,58, de modo que cada fraude "
    "pesa en el entrenamiento lo que 27,58 operaciones legítimas. En la regresión "
    "logística y en el Random Forest se aplica el mecanismo equivalente de pesos "
    "balanceados por clase. Siguiendo el argumento de Dal Pozzolo et al. (2015) sobre la "
    "distorsión de las probabilidades predichas, se descarta el submuestreo de la clase "
    "mayoritaria y el sobre-muestreo sintético de la minoritaria.", body))
story.append(Paragraph(
    "La validación se realiza por validación cruzada estratificada de 3 particiones "
    "con semilla fija, lo que preserva la prevalencia del 3,50 % en cada partición y "
    "permite reportar media y desvío entre ellas. La elección de tres particiones responde "
    "al costo de cómputo: cada corrida completa entrena doce modelos sobre 590.540 filas y "
    "390 columnas. Los desvíos observados entre particiones, reportados en la sección 4.1, "
    "resultan lo bastante pequeños como para que un número mayor de particiones no "
    "cambiara las conclusiones comparativas.", body))

story.append(Paragraph("3.6 Selección de hiperparámetros", h2))
story.append(Paragraph(
    "Los valores indicados en la sección anterior no se fijaron arbitrariamente. El punto "
    "de partida fueron las configuraciones habituales para <i>boosting</i> sobre datos "
    "tabulares de este volumen, y a continuación se verificó, mediante una búsqueda "
    "automática, que no hubiera una región del espacio de hiperparámetros claramente "
    "superior que estuviera quedando fuera del análisis. La búsqueda se implementó con "
    "Optuna (Akiba et al., 2019) sobre XGBoost, utilizando su estimador de Parzen "
    "estructurado en árbol, que concentra las evaluaciones en las regiones más "
    "prometedoras en lugar de recorrer una grilla fija. Se exploraron 25 "
    "configuraciones variando cantidad de árboles, profundidad máxima, tasa de "
    "aprendizaje, fracción de filas y de columnas por árbol, peso mínimo por hoja, los dos "
    "términos de regularización y la ganancia mínima para dividir un nodo. Cada "
    "configuración se evaluó por PR-AUC sobre una partición de validación del 20 % "
    "estratificada, separada del entrenamiento con la misma semilla.", body))
story.append(Paragraph(
    "La mejor configuración alcanzó un PR-AUC de 0,823 sobre esa partición, con 300 "
    "árboles, profundidad máxima 10, tasa de aprendizaje 0,096, 76 % de filas y 84 % de "
    "columnas por árbol y una regularización débil. De la búsqueda se desprende, ante "
    "todo, que la profundidad es el hiperparámetro que manda: ninguna configuración con "
    "profundidad 4 a 6 supera el 0,70 de PR-AUC, mientras que todas las que pasan de 0,80 "
    "usan profundidad 9 o 10. Dentro de ese régimen, en cambio, la ganancia respecto de la "
    "configuración manual es moderada, y se consigue con un modelo más profundo y por lo "
    "tanto más expuesto a sobreajustar en otra partición.", body))
story.append(Paragraph(
    "Los resultados de la sección 4 se reportan, entonces, con la configuración manual, "
    "idéntica en todos los experimentos: así la comparación entre los cuatro modelos y "
    "entre los dos conjuntos de variables mide lo que pretende medir y no una diferencia "
    "de ajuste. La búsqueda automática queda como control, que es para lo que sirve acá: "
    "muestra que los hiperparámetros elegidos están en la región correcta del espacio y "
    "que las conclusiones no se apoyan en un modelo mal calibrado. Cabe aclarar, por "
    "último, que el 0,823 no es comparable con los valores de la sección 4.1, porque "
    "proviene de una sola partición de retención y no de validación cruzada.", body))
story.append(Paragraph(
    "Todo el procesamiento se hizo en Python. La manipulación de los datos se apoya en "
    "pandas (McKinney, 2010) y NumPy (Harris et al., 2020); la regresión logística, el "
    "Random Forest, las particiones estratificadas y el cálculo de métricas provienen de "
    "scikit-learn (Pedregosa et al., 2011); los dos algoritmos de <i>boosting</i> "
    "corresponden a las implementaciones de referencia de XGBoost (Chen &amp; Guestrin, "
    "2016) y LightGBM (Ke et al., 2017); la atribución de contribuciones usa la biblioteca "
    "SHAP (Lundberg &amp; Lee, 2017) y la búsqueda de hiperparámetros, Optuna (Akiba et "
    "al., 2019). Los gráficos se generaron con Matplotlib (Hunter, 2007) y seaborn "
    "(Waskom, 2021). La sección 7.2 detalla las versiones exactas de cada una.", body))

story.append(Paragraph("3.7 Selección de características", h2))
story.append(Paragraph(
    "El pipeline trabaja con las 390 columnas y no aplica ningún filtro automático previo. "
    "Por un lado, los algoritmos de árboles ya seleccionan de hecho al decidir en qué "
    "variable dividir cada nodo. Por otro, un filtro previo agregaría una decisión más que "
    "terminaría confundiéndose con lo que se quiere medir, que es el aporte del bloque "
    "anónimo. En lugar de filtrar se recurre al experimento ablativo: entrenar el mismo "
    "modelo, con los mismos hiperparámetros y las mismas particiones, primero sobre las "
    "390 columnas y después sobre las 51 interpretables, y comparar. La diferencia entre "
    "ambas corridas se puede atribuir al bloque anónimo, y es la medición que reporta la "
    "sección 4.2.", body))

story.append(Paragraph("3.8 Métricas de evaluación", h2))
story.append(Paragraph(
    "La métrica principal es el área bajo la curva de precisión-exhaustividad "
    "(PR-AUC), siguiendo la recomendación de Dal Pozzolo et al. (2015) para escenarios de "
    "desbalance extremo. A diferencia de la curva ROC, la curva de precisión-exhaustividad "
    "depende de la prevalencia de la clase positiva y penaliza directamente los falsos "
    "positivos, que en fraude son el costo operativo dominante: cada alerta falsa consume "
    "revisión manual o fricciona a un cliente legítimo. Su valor de referencia para un "
    "clasificador aleatorio es la prevalencia misma, 0,035 en este dataset.", body))
story.append(Paragraph(
    "Se reporta además el ROC-AUC, no como criterio de decisión sino para permitir "
    "la comparación con la literatura previa sobre el dataset, que lo utiliza como métrica "
    "estándar. El F1 con umbral 0,5 se incluye como referencia operativa de "
    "clasificación binaria, con la salvedad de que 0,5 es un umbral por defecto y no una "
    "elección justificada por el problema; la sección 4.5 discute esa limitación. Se "
    "descarta explícitamente la <i>exactitud</i>: un clasificador trivial que declare "
    "legítima toda operación alcanza el 96,5 % sin detectar un solo fraude.", body))

# ---------------------------------------------------------- 5. RESULT --
story.append(Paragraph("4. Resultados y discusión", h1))

story.append(Paragraph("4.1 Comparativa de modelos", h2))
story.append(Paragraph(
    "La Tabla 2 y la Figura 5 resumen el desempeño de los cuatro modelos evaluados "
    "sobre las 590.540 filas y las 390 variables del pipeline completo, con validación "
    "cruzada estratificada de 3 particiones.", body))
story.append(metrics_table())
story.append(Paragraph(
    "<b>Tabla 2.</b> Métricas por modelo. Cada celda muestra media ± desvío "
    "estándar sobre las 3 particiones.", caption))
story.append(img("12_model_compare.png", 13.0, base=FIGS))
story.append(Paragraph(
    "<b>Figura 5.</b> Comparativa visual de PR-AUC, ROC-AUC y F1 (umbral 0,5) por "
    "modelo. Las barras de error corresponden al desvío estándar entre particiones.",
    caption))
lgb_pr = R["models"]["lightgbm"]["summary"]["pr_auc"]["mean"]
xgb_pr = R["models"]["xgboost"]["summary"]["pr_auc"]["mean"]
rf_pr  = R["models"]["rf"]["summary"]["pr_auc"]["mean"]
lr_pr  = R["models"]["logreg"]["summary"]["pr_auc"]["mean"]
story.append(Paragraph(
    "El orden es el que anticipaba la literatura. LightGBM obtiene el mejor "
    "desempeño con un PR-AUC de " + f"{lgb_pr:.3f}".replace(".", ",") + ", seguido de "
    "cerca por XGBoost (" + f"{xgb_pr:.3f}".replace(".", ",") + "); el "
    "Random Forest queda claramente por detrás (" + f"{rf_pr:.3f}".replace(".", ",") +
    ") y la regresión logística muy lejos (" + f"{lr_pr:.3f}".replace(".", ",") + "). "
    "H1 y H2 quedan verificadas: los modelos de árboles superan al lineal, y el "
    "<i>boosting</i> supera al promediado de árboles. Los desvíos entre particiones son "
    "inferiores a 0,02 de PR-AUC en los cuatro modelos, de modo que el ordenamiento es "
    "estable frente al muestreo y no depende de una partición afortunada.", body))
story.append(Paragraph(
    "Un PR-AUC de " + f"{lr_pr:.3f}".replace(".", ",") + " frente a "
    + f"{lgb_pr:.3f}".replace(".", ",") + " es, de todos modos, una brecha grande incluso "
    "tratándose de una línea base, y vale detenerse en de dónde sale. Buena parte no se "
    "explica por la capacidad expresiva del modelo sino por el tratamiento de los valores "
    "ausentes. Los tres modelos de árboles reciben los faltantes sin imputar y aprenden "
    "una dirección de ramificación propia para ellos; como mostró la sección 3.4, el "
    "patrón de ausencia porta señal —la presencia del registro de identidad duplica con "
    "creces la probabilidad de fraude—, de modo que la aprovechan. A la logística, en "
    "cambio, los faltantes le llegan imputados por la mediana: la ausencia queda "
    "indistinguible de un valor central observado y la señal se pierde. Hay un segundo "
    "factor. La codificación por frecuencia produce variables cuya relación con la "
    "etiqueta no es monótona, porque lo muy frecuente y lo muy raro pueden resultar "
    "sospechosos por motivos distintos, y un modelo lineal no representa esa forma sin "
    "transformaciones adicionales. El número obtenido mide entonces el desempeño de la "
    "regresión logística <i>bajo este preprocesamiento</i>, no el techo del modelo lineal. "
    "Con indicadores explícitos de ausencia y discretización de las variables continuas la "
    "brecha se reduciría, aunque por lo que reportan Bhattacharyya et al. (2011) no "
    "llegaría a cerrarse. La sección 5.3 recoge esa verificación como trabajo pendiente.", body))

story.append(Paragraph("4.2 Aporte de las variables V*", h2))
story.append(Paragraph(
    "Para cuantificar el aporte marginal de las 339 variables V* anónimas, se "
    "reentrenó LightGBM (el mejor modelo de la Sección 4.1) sobre dos pipelines: "
    "uno con todas las variables (390 variables) y otro reducido a las 51 interpretables. "
    "Los resultados se muestran en la Tabla 3 y en la Figura 6.", body))
story.append(vstar_table())
story.append(Paragraph(
    "<b>Tabla 3.</b> Comparativa LightGBM con y sin las variables V*. Δ = con "
    "− sin.", caption))
story.append(img("13_experiment_v.png", 12.5, base=FIGS))
story.append(Paragraph(
    "<b>Figura 6.</b> LightGBM entrenado con y sin las variables anónimas, sobre las "
    "mismas 3 particiones de validación cruzada. Las diferencias entre ambas variantes "
    "son visualmente indistinguibles en las tres métricas.", caption))
delta_pr = EV["delta_with_minus_without"]["pr_auc"]
story.append(Paragraph(
    "La diferencia es de " + f"{delta_pr:+.4f}".replace(".", ",") + " de PR-AUC a "
    "favor del pipeline completo: agregar 339 columnas al modelo mejora la métrica "
    "principal en poco más de un punto en la tercera cifra decimal, una magnitud del mismo "
    "orden que el desvío entre particiones. La hipótesis H3 queda refutada: el "
    "bloque anónimo no aporta una fracción significativa del poder predictivo por sobre "
    "las variables interpretables del dominio.", body))
story.append(Paragraph(
    "El grueso de la señal está, entonces, en variables cuyo significado se conoce: monto, "
    "atributos de tarjeta, dirección, dominios de correo, contadores por tarjeta, "
    "verificaciones y presencia del registro de identidad. Para un despliegue esto importa "
    "bastante. Un modelo de 51 variables rinde igual que uno de 390, con un séptimo de las "
    "columnas a mantener, menor costo de entrenamiento e inferencia, y con cada decisión "
    "explicable ante un área de cumplimiento normativo o ante el cliente al que se le "
    "rechaza una operación. Suele darse por sentado que la interpretabilidad se paga en "
    "desempeño; en este dataset, al menos, no se paga casi nada.", body))

story.append(Paragraph("4.3 Interpretabilidad: ranking SHAP", h2))
story.append(Paragraph(
    "Para explicar cuáles son las variables más importantes se calcularon valores SHAP "
    "(Lundberg &amp; Lee, 2017) sobre una muestra de "
    + f"{SHAP_META['sample_size']:,}".replace(",", ".") + " transacciones del conjunto de validación. La Tabla 4 "
    "muestra las 15 variables de mayor contribución SHAP media y la Figura 7 las 20 principales.",
    body))
story.append(shap_table())
story.append(Paragraph(
    "<b>Tabla 4.</b> Las 15 variables de mayor contribución SHAP media sobre el modelo completo.", caption))
story.append(img("10_shap_top20.png", 13.0, base=FIGS))
story.append(Paragraph(
    "<b>Figura 7.</b> Las 20 variables de mayor contribución SHAP media sobre la muestra de "
    "validación. Predominan variables interpretables del dominio financiero.", caption))
story.append(Paragraph(
    "La variable que más contribuye a la predicción de fraude del modelo es "
    "<code>C13</code>, seguida de <code>TransactionAmt</code>, <code>V70</code>, "
    "<code>P_emaildomain</code> y <code>card2</code>. Vale aclarar qué mide exactamente "
    "este ranking, porque se presta a confusión: el valor informado es el promedio del "
    "valor absoluto de la contribución SHAP de cada variable sobre la muestra de "
    "validación, o sea cuánto mueve esa variable la puntuación de fraude, en cualquiera de "
    "las dos direcciones. No mide asociación entre la variable y la etiqueta, ni dice en "
    "qué sentido opera el efecto.", body))
story.append(Paragraph(
    "El resultado va en la línea de lo que anticipa la literatura reseñada en la sección "
    "1.2. <code>C13</code> pertenece a la familia de contadores por tarjeta descrita en la "
    "sección 3.2, que son las variables de agregación por titular que Whitrow et al. "
    "(2009) y Bahnsen et al. (2016) señalan como las de mayor poder discriminante. Que un "
    "contador quede por encima del monto de la operación respalda la tesis central de esa "
    "línea: el fraude se detecta mejor mirando el comportamiento acumulado de la tarjeta "
    "que la transacción aislada. Las cuatro "
    "posiciones siguientes, ocupadas por el monto, el dominio de correo del comprador y "
    "un atributo de tarjeta, completan el conjunto de señales que esa literatura reporta.", body))
story.append(Paragraph(
    "Hay sin embargo un punto que parece contradecir la sección 4.2: si las variables "
    "anónimas no aportan desempeño, <code>V70</code> no debería figurar tercera. La "
    "contradicción se disuelve al notar que las dos mediciones no preguntan lo mismo. SHAP "
    "mide cuánto usa el modelo una variable dado que la tiene disponible; el experimento "
    "ablativo mide cuánto pierde si se la quitan. Ambas coinciden únicamente cuando la "
    "variable aporta información que ninguna otra tiene. Supóngase que <code>V70</code> "
    "deriva de las mismas fuentes que alimentan a los contadores: el algoritmo puede "
    "preferirla para dividir un nodo, por resultarle más cómoda numéricamente, y acumular "
    "contribución alta; pero si se la elimina, reconstruye la misma partición con los "
    "contadores y el desempeño no se mueve. La estructura de bloques de la Figura 2 es "
    "compatible con esa redundancia. De ahí se sigue algo que no es exclusivo de este "
    "dataset: un ranking de importancia no prueba que la variable sea necesaria, y para "
    "decidir qué columnas mantener en producción hace falta la ablación además de la "
    "explicación.", body))

story.append(Paragraph("4.4 Análisis de falsos positivos", h2))
story.append(Paragraph(
    "Los falsos positivos —transacciones legítimas marcadas como fraude— concentran el "
    "costo operativo de un sistema de detección: cada uno consume revisión manual o genera "
    "fricción con un cliente genuino. De ahí el interés en saber qué señales los producen. "
    "El análisis se hizo sobre el modelo entrenado solo con las 51 variables "
    "interpretables, no sobre el pipeline completo. La razón principal es que, después del "
    "resultado de la sección 4.2, ese es el modelo que este trabajo propone llevar a "
    "producción, y sus errores son los que habría que gestionar. Hay también un motivo "
    "metodológico: en el modelo completo las atribuciones SHAP se reparten entre columnas "
    "redundantes, de modo que el peso de cada señal queda diluido y el ranking resulta más "
    "difícil de leer. Este modelo alcanza un PR-AUC de "
    + f"{SHAP_META_NOV['val_pr_auc']:.3f}".replace(".", ",") + " sobre la partición de "
    "retención, frente a " + f"{SHAP_META['val_pr_auc']:.3f}".replace(".", ",") + " del "
    f"pipeline completo, y produce {SHAP_META_NOV['n_fp_in_sample']} falsos positivos en "
    + "la muestra de " + f"{SHAP_META_NOV['sample_size']:,}".replace(",", ".") +
    " transacciones evaluadas, contra "
    f"{SHAP_META['n_fp_in_sample']} del modelo completo. La Figura 8 muestra el ranking "
    "de contribución SHAP restringido a ese subgrupo.", body))
story.append(img("16_shap_fp_nov.png", 12.0, base=FIGS))
story.append(Paragraph(
    "<b>Figura 8.</b> Contribución SHAP media restringida al subgrupo de falsos "
    "positivos, sobre el modelo entrenado con las 51 variables interpretables.", caption))
story.append(Paragraph(
    "El ranking en falsos positivos reproduce casi exactamente el ranking global del mismo "
    "modelo, con una excepción informativa: <code>C14</code> pasa del quinto lugar general "
    "al segundo, y su contribución media en este subgrupo es dos veces y media la que "
    "tiene sobre el conjunto completo, hasta quedar a la par de <code>C13</code>. Los dos contadores <code>C13</code> y "
    "<code>C14</code> concentran así el peso de la decisión errónea. Parece entonces que el "
    "modelo se equivoca cuando una tarjeta legítima presenta un nivel de actividad "
    "acumulada comparable al de las tarjetas comprometidas —compras múltiples en poco "
    "tiempo, varias direcciones o dispositivos asociados—, un perfil que también producen "
    "los clientes de alta frecuencia. La aparición de <code>card6</code> por encima de su "
    "posición general apunta en la misma dirección: cierto tipo de tarjeta concentra "
    "errores.", body))
story.append(Paragraph(
    "En el ranking no aparece ninguna variable que, por sí sola, explique la confusión, ni "
    "un patrón aislado que pudiera corregirse agregando una señal más. Los falsos "
    "positivos son casos ambiguos con la información disponible. Eso acota el tipo de "
    "mejora que tiene sentido perseguir: habría que incorporar contexto que hoy no está en "
    "el conjunto, como el historial del titular más allá de la ventana que capturan los "
    "contadores, o bien calibrar el umbral asumiendo de manera explícita cuántas alertas "
    "falsas tolera el negocio por cada fraude detectado.", body))

story.append(Paragraph("4.5 Discusión", h2))
story.append(Paragraph(
    "Conviene separar las hipótesis, porque no todas tienen el mismo estatus. H1 y H2 "
    "replican resultados conocidos. La ventaja de los ensambles de árboles sobre la "
    "regresión logística que reportan Bhattacharyya et al. (2011) se reproduce aquí con "
    "una brecha amplia, y la del <i>boosting</i> sobre el promediado de árboles era "
    "esperable a partir de Chen y Guestrin (2016) y Ke et al. (2017) para conjuntos de "
    "este tamaño. Que ambas se reproduzcan sobre otro dataset, con otro preprocesamiento y "
    "una década más tarde es justamente lo que se les pide en este trabajo: funcionan como "
    "control del pipeline antes de usarlo para la pregunta propia.", body))
story.append(Paragraph(
    "En términos absolutos, el ROC-AUC de 0,962 de LightGBM queda en el rango medio-alto "
    "de lo publicado sobre el dataset, por debajo de las soluciones mejor posicionadas en "
    "la competencia original (IEEE-CIS &amp; Vesta, 2019), que se apoyan en ingeniería de "
    "variables extensiva (agregaciones por identificadores de cliente reconstruidos, "
    "normalizaciones del monto por grupo, explotación de la estructura temporal) y en "
    "ensamblados de numerosos modelos. No era ese el objetivo acá. El pipeline se mantuvo "
    "simple y comparable entre variantes porque lo que interesa medir es la diferencia "
    "entre configuraciones, no el máximo alcanzable. Vale la pena notar, de todos modos, "
    "que el PR-AUC de 0,775 queda bastante por debajo del ROC-AUC, tal como anticipa el "
    "argumento de Dal Pozzolo et al. (2015): con una prevalencia del 3,5 %, la curva ROC "
    "da una impresión del desempeño más benévola que la que percibe el área operativa, y "
    "los casi veinte puntos de distancia entre ambas métricas miden esa discrepancia. "
    "Buena parte de la literatura sobre el dataset reporta solo ROC-AUC, lo que oscurece "
    "el problema.", body))
story.append(Paragraph(
    "H3 se refuta, y ahí está el resultado que el trabajo aporta. Las 339 variables "
    "anónimas suman "
    + f"{delta_pr:+.4f}".replace(".", ",") + " de PR-AUC sobre las 51 interpretables, un "
    "aporte del orden del ruido entre particiones. Esto contradice el supuesto implícito "
    "en las soluciones publicadas, que incorporan el bloque completo sin medir su "
    "contribución, y coincide con lo que sostienen Whitrow et al. (2009) y Bahnsen et al. "
    "(2016): la señal está en la agregación del comportamiento por titular, y una vez que "
    "esas agregaciones están presentes —aquí, en la familia de contadores— lo que se "
    "agregue encima rinde poco. Más que una rareza del dataset, el resultado funciona como "
    "confirmación por vía ablativa de una línea de trabajo que arranca casi dos décadas atrás.", body))
story.append(Paragraph(
    "El desacuerdo entre el ranking SHAP y el experimento ablativo, tratado en la sección "
    "4.3, merece una observación que va más allá de este dataset. Lundberg y Lee (2017) "
    "presentan SHAP como un método de explicación, destinado a mostrar qué usó el modelo "
    "para decidir, y no "
    "como criterio de selección de variables. La distinción está en el trabajo original, "
    "pero en la práctica los rankings SHAP se usan a menudo para resolver qué columnas "
    "mantener. Acá se ve el costo de esa confusión: una variable tercera en el ranking "
    "global resulta prescindible sin pérdida medible. Cuando hay redundancia entre "
    "variables, lo que el modelo usa y lo que el modelo necesita dejan de coincidir, y "
    "solo la ablación los separa.", body))
story.append(Paragraph("4.6 Limitaciones y posibles mejoras", h2))
story.append(Paragraph(
    "El resultado principal del trabajo se apoya en un diseño simple, y esa simplicidad "
    "tiene un precio. Hay varias limitaciones que conviene dejar asentadas, junto con la "
    "forma de levantarlas.", body))
story.append(Paragraph(
    "La más evidente es el umbral de decisión. El F1 de 0,58 corresponde al valor por "
    "defecto de 0,5, que no tiene ningún fundamento en el problema: el costo de un falso "
    "negativo —la pérdida por la operación que no se detecta— y el de un falso positivo "
    "—revisión manual y fricción con el cliente— son de órdenes distintos, y el umbral "
    "debería salir de esa relación. Calibrarlo sobre la curva de precisión-exhaustividad "
    "con una matriz de costos del negocio es la corrección natural.", body))
story.append(Paragraph(
    "La validación es otra. Al repartir las particiones al azar, operaciones posteriores "
    "pueden informar la predicción de operaciones anteriores, cosa que en producción no "
    "pasa. Dado el carácter adversarial del fenómeno que se señaló en la sección 1.1, un "
    "corte por marca temporal daría un desempeño menor y más realista, y además "
    "permitiría medir la deriva de los datos. En la misma línea, la validación cruzada usa "
    "k=3 por costo de cómputo; los desvíos observados son chicos y el ordenamiento entre "
    "modelos no se mueve, pero k=5 o k=10 daría intervalos más confiables, sobre todo para "
    "la diferencia de la sección 4.2, que es del orden del desvío entre particiones.", body))
story.append(Paragraph(
    "Queda también una limitación que no depende del diseño sino de los datos: como las "
    "variables V* no tienen semántica publicada, se puede medir que son redundantes pero "
    "no mostrar por qué. Un análisis de correlación o de información mutua entre ambos "
    "bloques daría al menos evidencia indirecta de la relación con los contadores.", body))
story.append(Paragraph(
    "Por último, sobre el alcance. La conclusión acerca del aporte marginal de las "
    "variables anónimas vale para este dataset, este preprocesamiento y esta familia de "
    "modelos. No puede extrapolarse sin más a otros conjuntos con variables propietarias, "
    "donde la redundancia con el bloque interpretable podría no darse. Repetir el "
    "experimento sobre otros corpus de fraude es lo que permitiría saber si el patrón es "
    "general.", body))

# ---------------------------------------------------------- 6. CONCL --
story.append(Paragraph("5. Conclusión", h1))

story.append(Paragraph("5.1 Resumen de hallazgos principales", h2))
story.append(bullets([
    "<b>LightGBM &gt; XGBoost &gt; Random Forest &gt;&gt; Regresión logística</b> con "
    "PR-AUC de " + f"{lgb_pr:.3f} / {xgb_pr:.3f} / {rf_pr:.3f} / {lr_pr:.3f}".replace('.', ',') + " respectivamente.",
    "<b>Las variables V* aportan Δ PR-AUC = " + f"{delta_pr:+.4f}".replace('.', ',') + "</b> sobre las 51 "
    "interpretables: aporte prácticamente despreciable.",
    "El ranking SHAP es coherente con el experimento anterior: las variables que más "
    "contribuyen a la predicción son las interpretables del dominio financiero (contadores "
    "por tarjeta, monto, atributos de tarjeta, dirección y dominios de correo).",
    "<b>Importancia no equivale a necesidad</b>: una variable anónima ocupa el tercer "
    "puesto del ranking SHAP y sin embargo su bloque completo resulta prescindible. La "
    "decisión sobre qué variables mantener requiere ablación, no solo explicación.",
    "Los <b>falsos positivos</b> del modelo interpretable se concentran en tarjetas "
    "legítimas con actividad acumulada alta, no en un patrón que una variable adicional "
    "pudiera corregir.",
    "Alta estabilidad entre particiones y pipeline reproducible de extremo a extremo.",
]))

story.append(Paragraph("5.2 Relación con los objetivos", h2))
story.append(Paragraph(
    "El primer objetivo, construir un modelo capaz de identificar transacciones "
    "fraudulentas, se cumple: LightGBM alcanza un PR-AUC de 0,775 y un ROC-AUC de 0,962 "
    "en validación cruzada. El segundo, identificar qué variables tienen mayor poder "
    "predictivo, también queda respondido, y con dos evidencias que apuntan en la misma "
    "dirección: el ranking SHAP y el experimento con y sin V* coinciden en que la señal "
    "está en las variables interpretables. Respecto de la pregunta planteada en la sección "
    "1.4, entonces, sí es posible predecir fraude a partir de las características "
    "transaccionales y contextuales con métricas de utilidad operativa, y las variables "
    "que concentran el poder predictivo son las clásicas del dominio financiero: en primer "
    "lugar los contadores de actividad por tarjeta, después el monto, los atributos de "
    "tarjeta y el dominio de correo. No las anonimizadas.", body))

story.append(Paragraph("5.3 Recomendaciones para futuros trabajos", h2))
story.append(bullets([
    "<b>Ingeniería de variables manual</b> sobre el subconjunto interpretable, en la línea "
    "de agregados temporales y ventanas móviles por tarjeta.",
    "<b>Partición temporal</b> por marca de tiempo, para simular la deriva de los datos "
    "en producción.",
    "<b>Umbral con costos asimétricos</b> derivados del negocio, a partir del costo "
    "relativo de un falso negativo frente a un falso positivo.",
    "<b>Apilado de modelos</b> (<i>stacking</i>) entre XGBoost y LightGBM para capturar variabilidad no "
    "compartida entre los dos boostings.",
    "<b>Validación con k=5 o k=10</b> para mayor robustez estadística.",
    "<b>Reevaluar la regresión logística</b> con indicadores explícitos de valor ausente y "
    "discretización de las variables continuas, para separar cuánto de su brecha frente a "
    "los árboles proviene del preprocesamiento y cuánto de la forma funcional del modelo "
    "(sección 4.1).",
]))

# ---------------------------------------------------------- 7. BIBLIO --
story.append(Paragraph("6. Bibliografía", h1))
for r in [
    "Akiba, T., Sano, S., Yanase, T., Ohta, T., &amp; Koyama, M. (2019). <i>Optuna: A Next-generation Hyperparameter Optimization Framework.</i> Proceedings of ACM SIGKDD, 2623–2631.",
    "Bahnsen, A. C., Aouada, D., Stojanovic, A., &amp; Ottersten, B. (2016). <i>Feature engineering strategies for credit card fraud detection.</i> Expert Systems with Applications, 51, 134–142.",
    "Bhattacharyya, S., Jha, S., Tharakunnel, K., &amp; Westland, J. C. (2011). <i>Data mining for credit card fraud: A comparative study.</i> Decision Support Systems, 50(3), 602–613.",
    "Chen, T., &amp; Guestrin, C. (2016). <i>XGBoost: A Scalable Tree Boosting System.</i> Proceedings of ACM SIGKDD, 785–794.",
    "Dal Pozzolo, A., Caelen, O., Johnson, R. A., &amp; Bontempi, G. (2015). <i>Calibrating probability with undersampling for unbalanced classification.</i> IEEE Symposium on Computational Intelligence, 159–166.",
    "Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). <i>Array programming with NumPy.</i> Nature, 585, 357–362.",
    "Hunter, J. D. (2007). <i>Matplotlib: A 2D graphics environment.</i> Computing in Science &amp; Engineering, 9(3), 90–95.",
    "IEEE-CIS &amp; Vesta Corporation (2019). <i>IEEE-CIS Fraud Detection</i> [Dataset]. Vesta Corporation.",
    "Juniper Research (2023). <i>E-Commerce Losses to Online Payment Fraud to Exceed $48 Billion Globally in 2023.</i> https://www.juniperresearch.com/press/ecommerce-losses-online-payment-fraud-2023",
    "Ke, G., Meng, Q., Finley, T., et al. (2017). <i>LightGBM: A Highly Efficient Gradient Boosting Decision Tree.</i> Advances in Neural Information Processing Systems, 30.",
    "Lundberg, S. M., &amp; Lee, S.-I. (2017). <i>A Unified Approach to Interpreting Model Predictions.</i> Advances in Neural Information Processing Systems, 30.",
    "McKinney, W. (2010). <i>Data structures for statistical computing in Python.</i> Proceedings of the 9th Python in Science Conference, 51–56.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). <i>Scikit-learn: Machine Learning in Python.</i> Journal of Machine Learning Research, 12, 2825–2830.",
    "Waskom, M. L. (2021). <i>seaborn: statistical data visualization.</i> Journal of Open Source Software, 6(60), 3021.",
    "Whitrow, C., Hand, D. J., Juszczak, P., Weston, D., &amp; Adams, N. M. (2009). <i>Transaction aggregation as a strategy for credit card fraud detection.</i> Data Mining and Knowledge Discovery, 18(1), 30–55.",
]:
    story.append(Paragraph(r, ref))

# ---------------------------------------------------------- 8. ANEXOS --
story.append(Paragraph("7. Anexos", h1))
story.append(Paragraph("7.1 Repositorio de código y reproducibilidad", h2))
story.append(Paragraph(
    f"El código completo del pipeline, incluyendo instrucciones de reproducibilidad y "
    f"comentarios inline, está disponible en el repositorio público "
    f"{REPO_URL}. La secuencia mínima de scripts para reproducir los resultados es: "
    "<code>01_inspect.py</code> → <code>02_eda.py</code> → <code>04_eda_anon.py</code> "
    "→ <code>05_train.py</code> → <code>12_train_lgbm.py</code> → "
    "<code>13_experiment_v_lgbm.py</code> → <code>14_shap_lgbm.py</code> → "
    "<code>16_shap_fp_interpretable.py</code>. La búsqueda de hiperparámetros de la "
    "sección 3.6 corresponde a <code>11_optuna.py</code>. Las instrucciones detalladas "
    "están en el archivo <code>README.md</code> del repositorio.", body))

story.append(Paragraph("7.2 Versiones del software utilizado", h2))
story.append(Paragraph(
    "La Tabla 5 lista las versiones exactas de las bibliotecas usadas. El archivo "
    "<code>requirements.txt</code> del repositorio permite recrear el entorno con "
    "<code>pip install -r requirements.txt</code>. El sistema operativo de desarrollo fue "
    "Windows 11; las bibliotecas son multiplataforma y el pipeline se probó en "
    "Python 3.13.", body))
story.append(KeepTogether([
    versions_table(),
    Paragraph("<b>Tabla 5.</b> Versiones de las bibliotecas usadas en el pipeline.", caption),
]))

# ---------------------------------------------------------- build --
doc.build(story)
print(f"PDF generado -> {OUT}")
