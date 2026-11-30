"""Fill the IDEAS Autumn Internship report template with this project's content.

Every number below is copied from the saved results (reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md and
results/<experiment>/<id>/summary.json). Items the project files cannot tell us are left as red placeholders.
"""
import copy
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

ROOT = Path("/Users/nandagopal/Desktop/ISI Project")
TEMPLATE = ROOT / "Section 2 Autumn Internship 2026 - Project Report Template.docx"
OUT = Path(sys.argv[1])
DESC_FIG = Path(sys.argv[2])
RES = ROOT / "results"
FIG = {
    "ci": RES / "statistical_analysis/20261119_175934/figures/rmse_confidence_intervals.png",
    "sig": RES / "statistical_analysis/20261119_175934/figures/significance_matrix.png",
    "loss": RES / "ablation_study/20261119_180911/figures/loss_curves.png",
    "avp": RES / "ablation_study/20261119_180911/figures/actual_vs_predicted.png",
    "depth": RES / "ablation_study/20261119_180911/figures/depth_qubits.png",
    "imp": RES / "parameter_sensitivity/20261119_165548/figures/importance_heatmap.png",
    "miss": RES / "missing_data_comparison/20261114_154858/figures/rate_vs_imputation_rmse.png",
    "down": RES / "missing_data_comparison/20261114_154858/figures/rate_vs_downstream_rul.png",
    "latam": RES / "latin_america_dataset_comparison/20261114_170005/figures/per_dataset_performance.png",
    "cx": RES / "complexity_analysis/20261114_165942/figures/complexity_comparison.png",
    "qubits": RES / "complexity_analysis/20261114_165942/figures/qubits_theory_vs_measured.png",
}
RED = RGBColor(0xC0, 0x00, 0x00)
TNR = "Times New Roman"

doc = Document(str(TEMPLATE))
P = doc.paragraphs


def set_text(p, text, color=None, keep_first_run=True):
    """Replace a paragraph's text, keeping the first run's formatting."""
    runs = p.runs
    if not runs:
        r = p.add_run(text)
    else:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        r = runs[0]
    if color is not None:
        r.font.color.rgb = color
    return r


# ------------------------------------------------------------------ cover page
heading_proto = copy.deepcopy(P[19]._p)       # "Abstract" heading: 20 pt bold, page break before
set_text(P[0], "AUTUMN INTERNSHIP PROJECT REPORT", color=RGBColor(0, 0, 0))
P[0].runs[0].font.bold = True
set_text(P[3], "Quantum-Enhanced Agentic Digital Twin for Predictive Maintenance with Missing Sensor Data")
set_text(P[4], "[Please confirm this is exactly the project title assigned to you; replace it if not]", color=RED)
# Authors exactly as in the IEEE paper (documentation/paper/quantum_rul_paper.tex): 2 x 2 borderless block
AUTHORS = [
    ("Malladi Nanda Gopal", ["Computing Technologies, School of Computing", "SRM Institute of Science and Technology"],
     "Chennai, India", "nandagopal.m08@gmail.com"),
    ("Khushi", ["Institute for Advanced Research in Science (IARSc)"], "Bengaluru, Karnataka, India",
     "khushik1617@gmail.com"),
    ("P Hemanth Kumar", ["GITAM University"], "Visakhapatnam, India", "hemanthkumarpeddinti955@gmail.com"),
    ("Suvra Jyoti Choudhury", ["Dept. of Computer Science and Engineering",
                               "Indian Institute of Information Technology (IIIT) Nagpur"],
     "Nagpur, India", "schoudhury@iiitn.ac.in"),
]
set_text(P[7], "Course / batch: [to be filled]")
P[7].runs[0].font.size = Pt(14)
P[7].runs[0].font.color.rgb = RED
_tbl = doc.add_table(rows=2, cols=2)           # created at the end of the body, then moved under the title
_tbl.alignment = 1
for k, (name, affs, city, mail) in enumerate(AUTHORS):
    cell = _tbl.cell(k // 2, k % 2)
    cell.width = Inches(3.2)
    lines = [(name, 13, True, False)] + [(a, 11, False, True) for a in affs] + [(city, 11, False, False),
                                                                              (mail, 11, False, False)]
    for i, (text, size, bold, italic) in enumerate(lines):
        par = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(0 if i < len(lines) - 1 else 12)
        r = par.add_run(text)
        r.font.name, r.font.size, r.bold, r.italic = TNR, Pt(size), bold, italic
P[6]._p.addnext(_tbl._tbl)                     # author block takes the place of "Student Name"
P[8]._p.getparent().remove(P[8]._p)            # course/institute line now covered by the author block + course line
P[12].paragraph_format.space_before = Pt(18)       # internship period line
for i in (9, 10, 11):                         # drop the template's blank spacer lines to keep the cover on one page
    if not P[i].text.strip():
        P[i]._p.getparent().remove(P[i]._p)
set_text(P[13], "")                            # "(Do not change the dates)" instruction removed; dates unchanged
set_text(P[17], "Project Mentor: [Mentor name — to be filled]")

# ------------------------------------------------------------------ remove the template's body after the cover
body = doc.element.body
start = P[19]._p
el = start
while el is not None:
    nxt = el.getnext()
    if el.tag != qn("w:sectPr"):
        body.remove(el)
    el = nxt
sectPr = body.find(qn("w:sectPr"))


def _append(el):
    sectPr.addprevious(el)
    return el


def heading(text):
    el = copy.deepcopy(heading_proto)
    _append(el)
    from docx.text.paragraph import Paragraph
    p = Paragraph(el, doc._body)
    set_text(p, text)
    p.paragraph_format.page_break_before = True
    return p


def _new_par():
    p = doc.add_paragraph()            # appended before sectPr by python-docx
    return p


def para(text="", bold_prefix=None, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic=False, color=None, space_after=6):
    p = _new_par()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.name, r.font.size = TNR, Pt(size)
    r = p.add_run(text)
    r.font.name, r.font.size, r.italic = TNR, Pt(size), italic
    if color is not None:
        r.font.color.rgb = color
    return p


def sub(text, size=14):
    p = _new_par()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold, r.font.name, r.font.size = True, TNR, Pt(size)
    return p


def bullets(items, numbered=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    for i, it in enumerate(items, 1):
        p = _new_par()
        p.alignment = align
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        lead = f"{i}.\t" if numbered else "•\t"
        if isinstance(it, tuple):
            r = p.add_run(lead + it[0])
            r.bold = True
            r.font.name, r.font.size = TNR, Pt(12)
            r = p.add_run(it[1])
        else:
            r = p.add_run(lead + it)
        r.font.name, r.font.size = TNR, Pt(12)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))


def caption(text):
    p = _new_par()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    r.italic, r.font.name, r.font.size = True, TNR, Pt(10)


def figure(path, text, width=6.2):
    p = _new_par()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    caption(text)


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, title=None, widths=None, size=9.5, highlight=None):
    if title:
        caption_p = _new_par()
        caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_p.paragraph_format.keep_with_next = True
        caption_p.paragraph_format.space_before = Pt(6)
        r = caption_p.add_run(title)
        r.bold, r.font.name, r.font.size = True, TNR, Pt(10)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), "A6ACB8")
        borders.append(b)
    tblPr.append(borders)
    t.alignment = 1
    for i, row in enumerate([header] + rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v))
            r.font.name, r.font.size = TNR, Pt(size)
            if i == 0:
                r.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
                _shade(c, "14213D")
            elif highlight and highlight(row):
                r.bold = True
                _shade(c, "FFF6E0")
    if widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[j] * 1440)))
        tblW = t._tbl.tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW"); t._tbl.tblPr.append(tblW)
        tblW.set(qn("w:type"), "dxa"); tblW.set(qn("w:w"), str(int(sum(widths) * 1440)))
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(layout)
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Inches(w)
    _new_par().paragraph_format.space_after = Pt(2)
    return t


def placeholder(text):
    para(text, color=RED, italic=True)


Q = lambda row: str(row[0]).startswith("Quantum")          # noqa: E731

# ================================================================== ABSTRACT
heading("Abstract")
para("Jet-engine sensors often drop out, yet maintenance decisions depend on predicting each engine's remaining useful "
     "life (RUL). This project built a quantum-enhanced, agentic digital twin for predictive maintenance on the NASA "
     "C-MAPSS FD001 turbofan data set. Three hybrid quantum–classical sequence models — a Quantum LSTM, a Quantum "
     "Transformer and a Quantum CNN-LSTM, each using 4-qubit variational circuits simulated in PennyLane — were trained "
     "for RUL prediction and for imputing 10–50 % missing sensor values. Each quantum model was compared with a "
     "same-size classical twin in which every circuit is replaced by a classical layer, so that any difference can be "
     "attributed to the circuit. A LangGraph agent automates data checking, imputation, verification, retry and "
     "forecasting, and a FastAPI backend with a React dashboard runs the system locally. Six research experiments were "
     "carried out: a 10-model statistical comparison, an ablation study, a 270-run sensitivity analysis, a missing-data "
     "comparison, a transfer study on three Brazilian industrial data sets and a computational-complexity analysis. "
     "The Quantum LSTM reached a test RMSE of 17.72 ± 0.33 cycles and 91.2 % accuracy in flagging engines that fail "
     "within 30 cycles, but no quantum model was significantly better than its classical twin, the classical GRU was "
     "most accurate (16.52 cycles), and MICE was the best imputer in all 15 missing-data conditions. Circuit simulation "
     "made the Quantum LSTM 104 times slower than its twin, so no quantum advantage is claimed.")

# ================================================================== INTRODUCTION
heading("Introduction")
sub("Relevance")
para("Predictive maintenance estimates how long a machine can keep running before it fails, so that repairs are made "
     "neither too early (wasting useful life) nor too late (risking failure and unplanned downtime). For aircraft "
     "engines the key quantity is the remaining useful life (RUL), measured in operating cycles. RUL models are trained "
     "on multivariate sensor time series, but in practice sensors fail, lose connection or are switched off, so 10–50 % "
     "of the readings can be missing. A useful system must therefore both fill the gaps and forecast RUL reliably.")
sub("Technology involved")
bullets([
    ("Quantum machine learning: ", "variational quantum circuits (VQCs) — angle encoding with RY rotations, strongly "
     "entangling layers and Pauli-Z read-out — used as small trainable layers inside neural networks (PennyLane, "
     "simulated exactly on the CPU; cross-checked with Qiskit)."),
    ("Deep sequence models: ", "LSTM, GRU, Transformer and CNN-LSTM networks in PyTorch; ridge regression and random "
     "forests in scikit-learn."),
    ("Agentic AI: ", "a LangGraph agent with LangChain tools that checks data quality, plans and runs an imputation, "
     "verifies it, retries with another method if needed, forecasts RUL and writes a report."),
    ("Digital twin and application: ", "FastAPI backend, React dashboard, local file and SQLite storage, run fully on a "
     "MacBook (Apple M4) from the macOS terminal."),
    ("Statistics: ", "paired bootstrap confidence intervals, Wilcoxon signed-rank tests with Holm correction, Friedman "
     "and Iman–Davenport tests."),
])
sub("Background survey")
para("C-MAPSS [1] is the standard benchmark for turbofan RUL prediction; recurrent networks such as the LSTM [5], [3], "
     "GRU [6] and convolutional networks [4] are common baselines, usually with an RUL target capped at about 125 "
     "cycles [2]. Variational quantum circuits [9], [10] have been inserted into LSTM cells (Quantum LSTM, Chen et al. "
     "[11]) and into self-attention (Di Sipio et al. [12]) and are trained with automatic differentiation in "
     "PennyLane [13]. Reported benefits of such hybrid models are often measured against classical baselines of a "
     "different size or training set-up, so it is unclear whether the circuit itself helps. For missing data, Rubin "
     "[21] distinguishes missing completely at random (MCAR), at random (MAR) and not at random; multivariate "
     "imputation by chained equations (MICE) [22] is a strong classical method. Demšar [16] recommends the Friedman "
     "test with corrected pairwise tests to compare several models.")
sub("Procedure used")
para("The project followed six steps: (1) prepare the C-MAPSS data without leakage; (2) hide 10–50 % of sensor values "
     "with random, sensor-dependent and outage patterns; (3) train three quantum models and their same-size classical "
     "twins for imputation and RUL prediction; (4) impute and forecast; (5) test the differences statistically over "
     "several seeds; (6) automate the workflow with an agent inside a digital-twin application. Six further research "
     "experiments then examined sensitivity, ablation, multi-model statistics, imputation methods, other data sets and "
     "computational cost.")
sub("Purpose of the project")
para("The purpose was to build a complete, locally running predictive-maintenance system that copes with missing "
     "sensor data, and to answer honestly whether quantum-enhanced sequence models help, compared with classical "
     "models of the same size trained in exactly the same way.")
sub("Training received during the first two weeks of the internship")
placeholder("[To be filled by the student: list of topics covered in the first two weeks of training]")

# ================================================================== OBJECTIVES
heading("Project Objective")
bullets([
    ("Build quantum sequence models: ", "implement a Quantum LSTM, a Quantum Transformer and a Quantum CNN-LSTM with "
     "4-qubit variational circuits, each with a same-size classical twin."),
    ("Predict remaining useful life: ", "forecast the RUL of the 100 official NASA C-MAPSS FD001 test engines, and flag "
     "engines that will fail within 30 cycles."),
    ("Handle missing sensor data: ", "impute 10–50 % missing values under random (MCAR), sensor-dependent (MAR) and "
     "outage patterns, and measure the effect on RUL prediction."),
    ("Compare fairly and test statistically: ", "evaluate ten models with paired tests over engines and seeds, an "
     "ablation, a sensitivity analysis, three additional data sets and a complexity analysis."),
    ("Automate with an AI agent: ", "deliver a LangGraph agent, FastAPI backend and React dashboard that run locally."),
], numbered=True)
sub("Hypotheses tested")
bullets([
    ("H1 (quantum vs classical twin): ", "H₀ — for each architecture, the quantum model and its classical twin have the "
     "same test RMSE. Tested with a Wilcoxon signed-rank test over the 100 test engines (Holm-corrected), a "
     "cluster bootstrap over engines and a paired t-interval over seeds; H₀ is rejected only if all three agree."),
    ("H2 (ten models): ", "H₀ — all ten models perform equally. Tested with the Friedman test (engines as blocks) and "
     "the Iman–Davenport F-test, followed by 45 Holm-corrected pairwise comparisons."),
    ("H3 (imputation): ", "H₀ — the best learned imputer and MICE have the same imputation error in each missing-data "
     "condition (paired tests, Holm-corrected)."),
])
para("No survey or sample survey was conducted; all data are public benchmark data sets.", italic=True)

# ================================================================== METHODOLOGY
heading("Methodology")
sub("1. Data collection")
para("The main data set is NASA C-MAPSS FD001 (PCoE data set 6) [1]: simulated run-to-failure trajectories of 100 "
     "training engines (20,631 rows) and 100 test engines (13,096 rows) with 3 operating settings and 21 sensors; "
     "the true RUL of each test engine is given in RUL_FD001.txt. Three openly licensed (CC BY 4.0) Brazilian data sets "
     "were downloaded for the transfer study: ONS hourly electricity load [25], ONS hourly reservoir levels [26] and "
     "the Petrobras 3W oil-well event data [23], [24]. No data were collected by survey.")
sub("2. Pre-processing and train/validation/test split")
bullets([
    "Six sensors that are constant in FD001 (sensors 1, 5, 10, 16, 18, 19) are dropped, leaving 15 informative sensors.",
    "Validation engines are split from the training engines by unit (never by row), and all scalers are fitted on "
    "training units only, so no information from validation or test engines leaks into training.",
    "Inputs are 24-cycle windows of the 15 standardised sensors. 1,200 training windows and 400 validation windows "
    "are drawn once with a fixed seed, so every model sees identical data (paired design).",
    "The test set is the official last window of each of the 100 test engines, scored against RUL_FD001.txt. The "
    "training target is RUL capped at 125 cycles (piecewise-linear convention).",
])
sub("3. Models")
para("Every quantum layer is the same variational circuit block: Linear(nᵢₙ → 4) → tanh·π/2 → angle encoding (RY) on 4 "
     "qubits → 2 strongly entangling layers → ⟨Z⟩ read-out on each qubit → Linear(4 → nₒᵤₜ). The circuit has 24 trainable "
     "angles, depth 9 and 20 gates, and is trained end to end with PyTorch through PennyLane.")
bullets([
    ("Quantum LSTM: ", "each of the four LSTM gate transforms is a circuit block (649 parameters, 96 in circuits)."),
    ("Quantum Transformer: ", "the query, key, value and feed-forward projections are circuit blocks; attention "
     "weights stay classical (761 parameters)."),
    ("Quantum CNN-LSTM: ", "one circuit applied to every 4-step patch (a 1-D 'quanvolution') followed by a Quantum "
     "LSTM (761 parameters)."),
    ("Classical twins: ", "the same three architectures with every circuit replaced by Linear(4, 4) + tanh; parameter "
     "counts within 3 % of the quantum models."),
    ("Other baselines: ", "standard LSTM (809 parameters), GRU (609), ridge regression and random forest."),
    ("Imputers: ", "the six sequence architectures are also trained as imputers (input = linearly interpolated window "
     "plus missingness mask; output = residual correction) and compared with zero, mean, median, last-value (LOCF), "
     "linear interpolation and MICE (scikit-learn IterativeImputer fitted on training engines only)."),
])
sub("4. Training, model selection and validation")
para("All neural models are trained with Adam (learning rate 0.01, batch 32, 10 epochs, MSE loss on RUL/125) and the "
     "checkpoint with the lowest validation RMSE is kept. Model and hyper-parameter choices are made on the validation "
     "engines only; the test engines are used once, for the final numbers. Each experiment is repeated over several "
     "seeds (42–46 for the 10-model comparison, 42–44 elsewhere) and reported as mean ± standard deviation.")
sub("5. Evaluation metrics and statistical tests")
bullets([
    "Regression: RMSE, MAE and R² on the 100 test engines (RUL in cycles).",
    "Classification view of the same predictions: an engine is positive if its true RUL ≤ 30 cycles (25 of 100 "
    "engines) and predicted positive if its predicted RUL ≤ 30; accuracy, precision, recall, F1, ROC-AUC and "
    "false-alarm rate are reported.",
    "Paired comparisons: RMSE difference, 95 % bootstrap interval over engines, 95 % t-interval over seeds and "
    "Wilcoxon signed-rank test with Holm correction. A difference is called significant only if the Holm-adjusted "
    "p < 0.05 and both intervals exclude 0. Practical relevance is |ΔRMSE| ≥ 1 cycle.",
    "Multi-model comparison: Friedman test with the 100 engines as blocks, Iman–Davenport F-test, and a Friedman test "
    "with seeds as blocks.",
])
sub("6. Missing-data protocol")
para("For each missing rate (10–50 %) and mechanism — MCAR (values dropped independently), MAR (missingness of a sensor "
     "driven by an always-observed sensor) and sensor outages (contiguous gaps) — the same seeded masks are applied "
     "to every method. Imputation error is measured only on the removed values, in standardised units, on 400 "
     "windows from held-out engines. The imputed test windows are then fed to the saved RUL models to measure the "
     "downstream effect on RUL error.")
sub("7. Research experiments")
table(["Experiment", "Design", "Runs"], [
    ["1. Parameter sensitivity", "One factor at a time (learning rate, optimiser, batch, hidden size, layers, window, "
     "epochs, qubits, circuit depth); Quantum LSTM, its twin, standard LSTM; 3 seeds", "270"],
    ["2. Ablation study", "Standard LSTM, parameter-matched LSTM, Quantum LSTM, Quantum LSTM with circuits → classical, "
     "circuits blanked at inference; depth 1–4 and 2–8 qubits", "5 seeds"],
    ["3. Ten-model statistics", "3 quantum models, 3 twins, LSTM, GRU, ridge, random forest; same data and engines", "5 seeds"],
    ["4. Missing data", "3 mechanisms × 5 rates × 12 imputers; downstream RUL with 3 RUL models", "3 seeds"],
    ["5. Latin-American data", "ONS load (4 regions), ONS reservoirs (3 plants), Petrobras 3W; Quantum LSTM vs twin, "
     "LSTM, ridge and naive baselines", "3 seeds"],
    ["6. Complexity", "Inference / training time, memory, circuit share, scaling with window, batch, qubits, layers; "
     "single thread, one model at a time", "measured"],
], title="Table 1. The six research experiments", widths=[1.6, 4.0, 0.8])
sub("8. Agent and digital-twin application")
para("A single LangGraph agent runs six steps — data quality → plan → impute → check → forecast → report. The plan step "
     "picks the imputer with the lowest measured benchmark error; the check step hides 15 % of the observed values, "
     "re-imputes them and rejects the imputation if it is clearly worse than expected, in which case the agent retries "
     "with the next method (at most three attempts). The final report is deterministic; an optional language-model "
     "narrative is rejected if it quotes any number that does not come from the tools. The FastAPI backend exposes "
     "training, prediction, digital-twin simulation, agent runs and research results, and the React dashboard shows "
     "them (pages such as Quantum Sequence Lab and Research Experiments).")
sub("9. Tools")
para("Python 3, PyTorch, PennyLane, Qiskit, scikit-learn, SciPy, pandas, NumPy, Matplotlib, LangGraph/LangChain, "
     "FastAPI, React (Vite, Recharts), SQLite; executed locally on macOS (Apple M4).")
sub("10. Code")
para("The complete source code is kept in the GitHub repository: https://github.com/Nandagopal08/Quantum-Enhanced-Sequence-Models-for-Remaining-Useful-Life-Prediction-in-an-Agentic-Digital-Twin")

# ================================================================== DATA ANALYSIS AND RESULTS
heading("Data Analysis and Results")
sub("A. Descriptive analysis")
table(["Quantity", "Value"], [
    ["Training engines / rows", "100 / 20,631"],
    ["Test engines / rows", "100 / 13,096"],
    ["Sensors (informative after dropping constant ones)", "21 (15)"],
    ["Training engine lifetime (min / median / mean / max cycles)", "128 / 199 / 206.3 / 362"],
    ["Observed cycles per test engine (min / median / max)", "31 / 133.5 / 303"],
    ["True RUL of test engines (min / median / mean / max)", "7 / 86 / 75.5 / 145"],
    ["Test engines failing within 30 cycles", "25 of 100"],
    ["Test engines with true RUL above the 125-cycle cap", "11 of 100"],
], title="Table 2. NASA C-MAPSS FD001 at a glance", widths=[4.4, 2.0])
figure(DESC_FIG, "Figure 1. Lifetimes of the training engines (left), true RUL of the test engines with the 30-cycle "
       "alert threshold (centre) and a degrading sensor in five training engines (right).")

sub("B. Comparative analysis of the ten models (prediction accuracy)")
ten = [
    ["GRU (standard)", "classical", "16.52 ± 0.97", "11.60", "0.830", "0.924", "0.828", "0.978", "609"],
    ["Ridge regression", "classical ML", "16.54 ± 0.00", "13.26", "0.830", "0.890", "0.718", "0.996", "361"],
    ["Quantum LSTM", "quantum", "17.72 ± 0.33", "12.14", "0.804", "0.912", "0.801", "0.974", "649"],
    ["Transformer twin", "classical twin", "17.96 ± 1.94", "13.50", "0.797", "0.910", "0.792", "0.975", "745"],
    ["LSTM (standard)", "classical", "18.04 ± 0.75", "12.35", "0.797", "0.920", "0.818", "0.969", "809"],
    ["LSTM twin", "classical twin", "18.65 ± 0.49", "12.51", "0.783", "0.910", "0.793", "0.968", "633"],
    ["Random forest", "classical ML", "18.97 ± 0.16", "13.94", "0.776", "0.888", "0.725", "0.966", "202,342"],
    ["Quantum Transformer", "quantum", "19.23 ± 0.86", "14.22", "0.769", "0.908", "0.786", "0.968", "761"],
    ["CNN-LSTM twin", "classical twin", "22.30 ± 0.55", "15.94", "0.690", "0.892", "0.753", "0.955", "741"],
    ["Quantum CNN-LSTM", "quantum", "22.99 ± 1.63", "16.68", "0.670", "0.888", "0.752", "0.934", "761"],
]
table(["Model", "Category", "Test RMSE", "MAE", "R²", "Accuracy", "F1", "ROC-AUC", "Params"], ten,
      title="Table 3. Ten models on the 100 FD001 test engines (mean over 5 seeds; accuracy = fails within 30 cycles)",
      widths=[1.35, 0.95, 0.95, 0.5, 0.5, 0.65, 0.45, 0.6, 0.6], size=8.5, highlight=Q)
figure(FIG["ci"], "Figure 2. Test RMSE with 95 % engine-bootstrap confidence intervals (orange = quantum, teal = classical "
       "twin, grey = other classical).", width=5.6)
para("The GRU and ridge regression have the lowest RMSE; the Quantum LSTM is third. All models flag engines that fail "
     "within 30 cycles with 88.8–92.4 % accuracy, and the differences in accuracy are within about one seed standard "
     "deviation.")

sub("C. Inferential analysis (hypothesis tests)")
table(["Test", "Statistic", "df", "p-value", "Decision"], [
    ["Friedman (blocks = 100 engines)", "χ² = 93.9", "9", "2.6 × 10⁻¹⁶", "reject H₀ (H2)"],
    ["Iman–Davenport F", "F = 11.54", "9, 891", "3 × 10⁻¹⁷", "reject H₀ (H2)"],
    ["Friedman (blocks = 5 seeds)", "χ² = 38.0", "9", "1.7 × 10⁻⁵", "reject H₀ (H2)"],
], title="Table 4. Do the ten models differ? (H2)", widths=[2.2, 1.1, 0.7, 1.2, 1.3])
table(["Pair", "ΔRMSE (cycles)", "95 % CI (engines)", "Holm p", "Decision (H1)"], [
    ["Quantum LSTM vs LSTM twin", "−0.93", "[−1.97, −0.06]", "1.00", "not significant"],
    ["Quantum Transformer vs Transformer twin", "+1.27", "[+0.32, +2.30]", "1.00", "not significant"],
    ["Quantum CNN-LSTM vs CNN-LSTM twin", "+0.69", "[−0.54, +1.83]", "0.81", "not significant"],
], title="Table 5. Quantum model vs its classical twin (H1; Holm-corrected Wilcoxon over engines)",
      widths=[2.4, 1.0, 1.3, 0.7, 1.2])
para("For the LSTM and Transformer pairs the engine-bootstrap interval excludes 0, but the engine-wise Wilcoxon test "
     "does not: the RMSE gap comes from a few engines with large errors, not from the typical engine. Under the stated "
     "rule (all three criteria must agree) H₀ is therefore not rejected.")
para("The models differ overall (H2 rejected), but H1 is not rejected for any architecture: no quantum model differs "
     "significantly from its classical twin. Of the 21 quantum-vs-classical pairs, the quantum model is significantly "
     "better in one (Quantum LSTM vs CNN-LSTM twin) and the classical model in six (five of them involve the Quantum "
     "CNN-LSTM).")
figure(FIG["sig"], "Figure 3. Pairwise significance matrix of the 45 model pairs (Holm-corrected).", width=4.6)

sub("D. Ablation study")
table(["Variant (5 seeds)", "Test RMSE", "R²", "Accuracy", "Params (circuit)"], [
    ["A  LSTM (standard, hidden 8)", "18.04 ± 0.75", "0.797", "0.920", "809 (0)"],
    ["A′ LSTM (parameter-matched, hidden 7)", "17.78 ± 0.55", "0.803", "0.924", "680 (0)"],
    ["B  Quantum LSTM", "17.72 ± 0.33", "0.804", "0.912", "649 (96)"],
    ["C  Quantum LSTM, circuits → classical", "18.65 ± 0.49", "0.783", "0.910", "633 (0)"],
    ["B₀ Quantum LSTM, circuits blanked at inference", "41.93 ± 0.87", "—", "—", "649 (96)"],
], title="Table 6. Ablation of the Quantum LSTM", widths=[2.8, 1.1, 0.6, 0.8, 1.1])
para("None of the four paired comparisons (B vs A, B vs A′, B vs C, C vs A) is significant (Holm-adjusted p = 1.0). "
     "Blanking the trained circuits raises the RMSE from 17.72 to 41.93, so the model does use its circuits — but a "
     "classical layer of the same width does as well. Changing the circuit depth (1–4 layers) moves the test RMSE by "
     "only 0.22 cycles; 2 qubits is the weakest setting, while training time rises from 254 s (2 qubits) to 1,824 s "
     "(8 qubits).")
figure(FIG["loss"], "Figure 4. Training loss and validation RMSE of the ablation variants (mean ± SD over 5 seeds).")
figure(FIG["avp"], "Figure 5. Predicted vs true RUL for the standard LSTM, the Quantum LSTM and its classical twin "
       "(seed 42).")
figure(FIG["depth"], "Figure 6. Quantum LSTM RMSE against the number of variational layers and qubits (3 seeds).")

sub("E. Parameter sensitivity")
table(["Model", "Most influential factors (validation RMSE range)", "Best single change (test RMSE change)"], [
    ["Quantum LSTM", "learning rate (2.29), window length (1.85)", "8 qubits (+0.03)"],
    ["LSTM twin", "window length (1.98), optimiser (1.48)", "RMSprop (−0.25)"],
    ["LSTM (standard)", "learning rate (1.79), optimiser (1.70)", "hidden 16 (−0.11)"],
], title="Table 7. One-factor-at-a-time sensitivity (270 runs, 3 seeds)", widths=[1.4, 3.1, 2.0])
para("Circuit settings (qubits 0.40, depth 0.29) matter little for the Quantum LSTM; SGD was the worst optimiser for "
     "every model. No single change improves any model's test RMSE by 1 cycle or more, so the comparison above is not "
     "caused by an unfavourable configuration.")
figure(FIG["imp"], "Figure 7. Factor importance (range of validation RMSE) for the three models.", width=5.0)

sub("F. Missing-data imputation")
table(["Method", "MCAR", "MAR", "Outages"], [
    ["MICE", "0.585", "0.549", "0.587"],
    ["Transformer twin", "0.621", "0.593", "0.624"],
    ["Quantum Transformer", "0.623", "0.594", "0.625"],
    ["LSTM twin", "0.628", "0.597", "0.629"],
    ["Quantum LSTM", "0.638", "0.607", "0.639"],
    ["CNN-LSTM twin", "0.666", "0.633", "0.673"],
    ["Quantum CNN-LSTM", "0.688", "0.649", "0.698"],
    ["Linear interpolation", "0.706", "0.662", "0.720"],
    ["Last value (LOCF)", "0.795", "0.738", "0.799"],
    ["Mean (= zero)", "0.867", "0.792", "0.867"],
], title="Table 8. Imputation RMSE (standardised units), mean over 10–50 % missing, 3 seeds",
      widths=[2.2, 1.0, 1.0, 1.0], highlight=lambda r: r[0] == "MICE")
table(["Imputer", "MCAR 30 %", "MCAR 50 %", "MAR 30 %", "MAR 50 %", "Outage 30 %", "Outage 50 %"], [
    ["Mean", "20.86", "26.50", "28.92", "35.93", "19.35", "21.42"],
    ["Linear", "18.11", "19.21", "18.05", "19.92", "17.92", "17.80"],
    ["MICE", "17.86", "18.67", "17.99", "19.07", "17.78", "17.44"],
    ["Quantum LSTM", "17.97", "19.34", "17.98", "19.71", "17.81", "17.93"],
    ["Quantum Transformer", "17.89", "19.33", "17.90", "19.72", "17.89", "17.85"],
    ["Transformer twin", "18.10", "19.21", "17.80", "19.76", "17.92", "17.98"],
], title="Table 9. Downstream RUL RMSE (cycles) of the Quantum LSTM after imputation (complete data: 17.50)",
      widths=[1.6, 0.8, 0.8, 0.8, 0.8, 0.85, 0.85], size=9, highlight=lambda r: r[0] == "MICE")
para("MICE has the lowest imputation error in all 15 conditions; the best learned imputer is significantly worse than "
     "MICE in 12 of 15 conditions and better in none (H3). The best quantum imputer is 6.5 % (MCAR), 8.3 % (MAR) and "
     "6.4 % (outages) worse than MICE, and quantum and twin imputers are almost identical. All learned imputers beat "
     "linear interpolation, LOCF and mean filling. For RUL prediction the differences are small: MICE gives the lowest "
     "RUL error in 5 of the 6 settings shown, the quantum imputers stay within 0.7 cycles of it, while mean filling "
     "raises the RUL error by up to 18.4 cycles.")
figure(FIG["miss"], "Figure 8. Imputation RMSE against the missing rate for MCAR, MAR and outages.")
figure(FIG["down"], "Figure 9. Downstream RUL error against the missing rate.")

sub("G. Latin-American (Brazilian) data sets")
table(["Data set (task)", "Quantum LSTM", "LSTM", "Best model / baseline"], [
    ["ONS load SE (RMSE, MWmed)", "1,378", "1,295", "ridge 753; persistence 1,532"],
    ["ONS load N (RMSE, MWmed)", "947", "503", "ridge 133; persistence 195"],
    ["ONS reservoir Sobradinho (RMSE, cm)", "3.77", "3.70", "LSTM 3.70; no-change 4.37"],
    ["ONS reservoir Salto Santiago (RMSE, cm)", "4.25", "4.37", "no-change 4.15"],
    ["Petrobras 3W events (F1)", "0.887", "0.888", "always-event 0.779"],
], title="Table 10. Selected results on the Brazilian data sets (mean over 3 seeds)", widths=[2.4, 1.1, 0.9, 2.1])
para("Over 24 (data set, region, seed) comparisons the Quantum LSTM beats its classical twin in 15, the standard LSTM "
     "in 7 and ridge regression in 12. Ridge regression is best for electricity load in every region, reservoir levels "
     "are hard to forecast better than 'no change', and on 3W the Quantum LSTM matches the standard LSTM. None of these "
     "data sets has RUL labels, so the tasks are forecasting and classification; no RUL labels were invented. "
     "Open data with a verifiable licence could not be confirmed for other Latin-American countries.")
figure(FIG["latam"], "Figure 10. Per-data-set performance of the models on the Brazilian data.")

sub("H. Computational complexity")
table(["Model", "Params", "Inference ms (batch 32)", "Train step ms", "Circuit share"], [
    ["LSTM (standard)", "809", "0.32", "1.5", "0 %"],
    ["GRU (standard)", "609", "0.30", "1.4", "0 %"],
    ["LSTM twin", "633", "1.78", "5.2", "0 %"],
    ["Quantum Transformer", "761", "12.40", "30.7", "97 %"],
    ["Quantum CNN-LSTM", "761", "92.99", "195.8", "98 %"],
    ["Quantum LSTM", "649", "184.36", "380.1", "98 %"],
], title="Table 11. Measured cost (single CPU thread, one model at a time)", widths=[1.8, 0.8, 1.6, 1.2, 1.1],
      highlight=Q)
para("Simulating the circuits takes 97–98 % of the quantum models' inference time; the Quantum LSTM is 104 times slower "
     "at inference and 73 times slower per training step than its twin. Time grows quickly with the number of qubits "
     "(184 ms at 4 qubits, 3,459 ms at 12 qubits, where a training step needs 5.4 GB of extra memory) because the "
     "simulator stores 2^q amplitudes.")
figure(FIG["qubits"], "Figure 11. Quantum LSTM inference time against the number of qubits: measured vs theory.",
       width=4.6)

# ================================================================== CONCLUSION
heading("Conclusion")
bullets([
    "A complete, locally running quantum-enhanced agentic digital twin was built: three quantum sequence models and "
    "their classical twins, a missing-data agent that checks and retries its own imputations, a FastAPI backend and a "
    "React dashboard.",
    "The Quantum LSTM predicts RUL with an RMSE of 17.72 cycles and 91.2 % accuracy for 30-cycle failure alerts, "
    "comparable to classical models of the same size.",
    "No quantum model is significantly better than its same-size classical twin (Table 5), and the ablation shows that "
    "the circuits are used but a classical layer of the same width does as well (Table 6). The classical GRU and ridge "
    "regression are the most accurate RUL models (Table 3).",
    "For missing data, MICE is the best imputer in all 15 conditions; learned imputers beat simple filling, and the "
    "choice of imputer changes the RUL error by less than 1 cycle except for mean filling (Tables 8–9).",
    "Circuit simulation makes quantum models one to two orders of magnitude slower (Table 11). The results are "
    "therefore not evidence of quantum advantage, and none is claimed.",
])
sub("Recommendations and future work")
bullets([
    "Run the circuits on real quantum hardware or noise-aware simulators (with shots and noise).",
    "Try larger circuits and joint quantum–classical hyper-parameter search.",
    "Extend to C-MAPSS FD002–FD004, more seeds and real field data with naturally missing values (including MNAR).",
    "Add verified data sets from other Latin-American countries and deploy the agent on live sensor streams.",
])

# ================================================================== APPENDICES
heading("APPENDICES")
sub("Appendix A: References")
refs = [
    "A. Saxena, K. Goebel, D. Simon and N. Eklund, \"Damage propagation modeling for aircraft engine run-to-failure simulation,\" Proc. Int. Conf. Prognostics and Health Management (PHM), 2008.",
    "F. O. Heimes, \"Recurrent neural networks for remaining useful life estimation,\" Proc. Int. Conf. PHM, 2008.",
    "S. Zheng, K. Ristovski, A. Farahat and C. Gupta, \"Long short-term memory network for remaining useful life estimation,\" Proc. IEEE ICPHM, 2017, pp. 88–95.",
    "X. Li, Q. Ding and J.-Q. Sun, \"Remaining useful life estimation in prognostics using deep convolution neural networks,\" Reliability Engineering & System Safety, vol. 172, pp. 1–11, 2018.",
    "S. Hochreiter and J. Schmidhuber, \"Long short-term memory,\" Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
    "K. Cho et al., \"Learning phrase representations using RNN encoder–decoder for statistical machine translation,\" Proc. EMNLP, 2014.",
    "A. Vaswani et al., \"Attention is all you need,\" Advances in Neural Information Processing Systems, vol. 30, 2017.",
    "J. Preskill, \"Quantum computing in the NISQ era and beyond,\" Quantum, vol. 2, p. 79, 2018.",
    "M. Cerezo et al., \"Variational quantum algorithms,\" Nature Reviews Physics, vol. 3, pp. 625–644, 2021.",
    "M. Schuld, A. Bocharov, K. M. Svore and N. Wiebe, \"Circuit-centric quantum classifiers,\" Physical Review A, vol. 101, 032308, 2020.",
    "S. Y.-C. Chen, S. Yoo and Y.-L. L. Fang, \"Quantum long short-term memory,\" Proc. IEEE ICASSP, 2022, pp. 8622–8626.",
    "R. Di Sipio, J.-H. Huang, S. Y.-C. Chen, S. Mangini and M. Worring, \"The dawn of quantum natural language processing,\" Proc. IEEE ICASSP, 2022, pp. 8612–8616.",
    "V. Bergholm et al., \"PennyLane: Automatic differentiation of hybrid quantum-classical computations,\" arXiv:1811.04968, 2018.",
    "A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" NeurIPS, 2019.",
    "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
    "J. Demšar, \"Statistical comparisons of classifiers over multiple data sets,\" Journal of Machine Learning Research, vol. 7, pp. 1–30, 2006.",
    "M. Friedman, \"The use of ranks to avoid the assumption of normality implicit in the analysis of variance,\" Journal of the American Statistical Association, vol. 32, pp. 675–701, 1937.",
    "R. L. Iman and J. M. Davenport, \"Approximations of the critical region of the Friedman statistic,\" Communications in Statistics – Theory and Methods, vol. 9, no. 6, pp. 571–595, 1980.",
    "F. Wilcoxon, \"Individual comparisons by ranking methods,\" Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.",
    "S. Holm, \"A simple sequentially rejective multiple test procedure,\" Scandinavian Journal of Statistics, vol. 6, pp. 65–70, 1979.",
    "D. B. Rubin, \"Inference and missing data,\" Biometrika, vol. 63, no. 3, pp. 581–592, 1976.",
    "S. van Buuren and K. Groothuis-Oudshoorn, \"mice: Multivariate imputation by chained equations in R,\" Journal of Statistical Software, vol. 45, no. 3, 2011.",
    "R. E. V. Vargas et al., \"A realistic and public dataset with rare undesirable real events in oil wells,\" Journal of Petroleum Science and Engineering, vol. 181, 106223, 2019.",
    "Petrobras, \"3W dataset,\" https://github.com/petrobras/3W",
    "Operador Nacional do Sistema Elétrico (ONS), \"Curva de carga horária\" (CC BY 4.0), https://dados.ons.org.br/dataset/curva-carga",
    "Operador Nacional do Sistema Elétrico (ONS), \"Dados hidrológicos – reservatórios (horário)\" (CC BY 4.0), https://dados.ons.org.br/dataset/dados-hidrologicos-res-ho",
    "NASA Prognostics Center of Excellence, \"Turbofan Engine Degradation Simulation Data Set (C-MAPSS),\" NASA PCoE Data Repository.",
]
for i, rtext in enumerate(refs, 1):
    p = para(f"[{i}] {rtext}", size=11, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=3)
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)
sub("Appendix B: Survey questionnaire")
para("Not applicable — no survey was conducted; the project uses public benchmark data sets only.")
sub("Appendix C: GitHub link for the code")
para("https://github.com/Nandagopal08/Quantum-Enhanced-Sequence-Models-for-Remaining-Useful-Life-Prediction-in-an-Agentic-Digital-Twin")
sub("Appendix D: Other documents")
bullets([
    "IEEE-format research paper: documentation/paper/quantum_rul_paper.pdf (in the repository).",
    "Project presentation: documentation/summary/Project_Presentation_Final.pptx and .pdf.",
    "Full experiment report: reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md; independent audit: "
    "reports/verification/FINAL_RESEARCH_VERIFICATION_REPORT.md.",
    "How to run the project locally: HOW_TO_RUN.md and documentation/INSTALLATION_AND_EXECUTION.md.",
], align=WD_ALIGN_PARAGRAPH.LEFT)
para("All of the above documents, including this report, are kept in the GitHub repository: " + "https://github.com/Nandagopal08/Quantum-Enhanced-Sequence-Models-for-Remaining-Useful-Life-Prediction-in-an-Agentic-Digital-Twin", align=WD_ALIGN_PARAGRAPH.LEFT)

doc.save(str(OUT))
print("saved", OUT)
