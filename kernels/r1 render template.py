"""R1 - fill supplement tables from A1 outputs, check every manuscript claim against the results ledger, and render
manuscript/supplement PDFs plus page previews.  Documents are embedded verbatim (DOCS) by orchestration/make_render.py."""
import glob, hashlib, html, json, math, os, re, shutil, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reportlab", "pymupdf", "pypandoc_binary"], check=False)
import numpy as np, pandas as pd
DOCS = json.loads(__DOCS__)
OUT = "/kaggle/working/r1"; os.makedirs(OUT, exist_ok=True)
def find(name):
    f = glob.glob(f"/kaggle/input/**/{name}", recursive=True); assert f, name; return f[0]
A1 = os.path.dirname(find("a1/RESULTS_LEDGER.json")); F1 = os.path.dirname(find("f1/F1_MANIFEST.json"))
LED = json.load(open(f"{A1}/RESULTS_LEDGER.json")); V = LED["values"]
rd = lambda f: pd.read_csv(f"{A1}/{f}")
def fmt(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{x:.{d}f}"
    return s.replace("-", "−")
def mdtable(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "-|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)
ci = lambda r, d=3: f"{fmt(r['mean'], d)} ({fmt(r['lo'], d)} to {fmt(r['hi'], d)})"

# -- S2
T3 = rd("T3_wc_contrasts.csv"); t = T3[(T3["pop"] == "test") & (T3.q == 0.5)]
names = {"tben_minus_prog": "T-benefit − prognosis", "sben_minus_prog": "S-benefit − prognosis", "dr_minus_prog": "DR-benefit − prognosis",
         "tben_minus_prog2x": "T-benefit − label-matched prognosis (privileged)", "tprog1_minus_prog": "treated-arm prognosis − prognosis",
         "perm_minus_random": "permuted control − random", "refspec_sben_minus_rfprog": "Reference specification (Ridge benefit − forest prognosis)",
         "tben_minus_oracle_tau": "T-benefit − privileged benefit", "tben_per_dose_minus_tben": "benefit per dose − T-benefit"}
rows = []
for c, lab in names.items():
    for cls in ("gbm", "ridge"):
        for match in ("count", "dose"):
            e = t[(t.contrast == c) & (t.cls == cls) & (t["match"] == match)].set_index("n_train")
            if not len(e):
                continue
            rows.append({"Contrast": lab, "Learner": cls.upper() if cls == "gbm" else "Ridge", "Matching": match,
                         **{f"n = {n}": ci(e.loc[n]) if n in e.index else "—" for n in (64, 256, 1024)}})
S2 = mdtable(pd.DataFrame(rows))
# -- S3
T2 = rd("T2_wc_gain_vs_random.csv"); g = T2[(T2["pop"] == "test") & (T2.q == 0.5) & (T2.cls == "gbm")]
kl = {"oracle_tau": "privileged benefit", "oracle_invprog": "privileged inverse prognosis", "oracle_prog": "privileged prognosis",
      "tben": "T-benefit", "sben": "S-benefit", "dr": "DR-benefit", "tben_per_dose": "T-benefit per dose", "prog": "prognosis (m0)",
      "tprog1": "treated-arm prognosis (m1)", "prog2x": "label-matched prognosis", "perm": "permuted control"}
rows = []
for k, lab in kl.items():
    for match in ("count", "dose"):
        e = g[(g.kind == k) & (g["match"] == match)].set_index("n_train")
        if len(e):
            rows.append({"Ranking": lab, "Matching": match, **{f"n = {n}": ci(e.loc[n]) if n in e.index else "—" for n in (64, 256, 1024)}})
S3 = mdtable(pd.DataFrame(rows))
# -- S4
T5 = rd("T5_wc_gates.csv"); T6 = rd("T6_wc_gate_duration_contrasts.csv")
order = ["test", "nominal_sub", "noise005", "missing010", "sgain075", "sgain125", "again075", "dP+02", "tau110", "delay010", "delay025"]
gates = ["always", "point", "iso", "boot_q10", "conf_ite", "ltt", "ltt_ood", "ltt_recal"]
d6 = T6[(T6.cls == "gbm") & (T6.n_train == 256) & (T6.minus == "never")].set_index(["pop", "gate"])
rows = []
for p in order:
    for gt in gates:
        e = T5[(T5["pop"] == p) & (T5.cls == "gbm") & (T5.n_train == 256) & (T5.gate == gt)]
        if not len(e):
            continue
        e = e.iloc[0]; dd = d6.loc[(p, gt)] if (p, gt) in d6.index else None
        rows.append({"Population": p, "Gate": gt, "Coverage": fmt(e.coverage_mean, 3),
                     "Duration − never": ci(dd) if dd is not None else "—",
                     "Net-harm / selecting": f"{int(e.cohorts_selected_set_net_harmful)}/{int(e.cohorts_with_selection)}",
                     "Certified slices": fmt(e.ltt_certified_mean, 2) if gt.startswith("ltt") else "",
                     "Novelty": fmt(e.ood_reject_frac_mean, 3) if gt == "ltt_ood" else ""})
S4 = mdtable(pd.DataFrame(rows))
# -- S5
rows = []
for tag in ("c3", "c3b"):
    a = json.load(open(f"{A1}/{tag}_EPI_ADEQUACY_GATE.json"))
    for k, lab in (("d_y0", "untreated"), ("d_y1", "treated"), ("d_tau", "benefit")):
        rows.append({"Controller": "A" if tag == "c3" else "B", "Quantity": lab, "Mean difference (95% CI)": ci(a[k]), "Eligibility agreement": fmt(a["eligibility_agreement"], 2), "Passed": a["passed"]})
S5a = mdtable(pd.DataFrame(rows))
rows = []
for m, lab in (("epi", "A (a priori)"), ("epib", "B (development-selected)")):
    T = rd(f"T3_{m}_contrasts.csv"); T = T[(T["pop"] == "test") & (T.q == 0.5) & (T.cls == "gbm")]
    for c in ("tben_minus_prog", "tben_minus_random", "prog_minus_random", "oracle_tau_minus_random", "perm_minus_random"):
        for match in ("count", "dose"):
            e = T[(T.contrast == c) & (T["match"] == match)].set_index("n_train")
            rows.append({"Controller": lab, "Contrast": c.replace("_minus_", " − ").replace("tben", "T-benefit").replace("prog", "prognosis").replace("oracle_tau", "privileged benefit").replace("perm", "permuted"),
                         "Matching": match, **{f"n = {n}": ci(e.loc[n], 4) for n in (64, 256, 1024)}})
S5b = mdtable(pd.DataFrame(rows))
rows = []
for m, lab in (("epi", "A"), ("epib", "B")):
    Z = rd(f"T11_{m}_zero_shot_transfer.csv"); Z = Z[(Z.q == 0.5) & (Z.n_train == 256)]
    for k in ("oracle_tau", "tben", "prog"):
        for cls in ("gbm", "ridge"):
            for match in ("count", "dose"):
                e = Z[(Z.kind == k) & (Z.cls == cls) & (Z["match"] == match)]
                if len(e):
                    rows.append({"Controller": lab, "Ranking": kl.get(k, k), "Learner": cls, "Matching": match, "Gain over random (95% CI)": ci(e.iloc[0], 4)})
S5c = mdtable(pd.DataFrame(rows))
# -- S7 claims check
C = pd.read_csv(pd.io.common.StringIO(DOCS["claims.csv"]))
res = []
for r in C.itertuples():
    v = V.get(r.ledger_key, {}).get("value")
    if v is None:
        res.append({"claim": r.claim, "printed": r.printed, "ledger_key": r.ledger_key, "ledger_value": None, "recomputed": None, "pass": False}); continue
    rec = round(float(v) * r.scale, int(r.decimals))
    ok = abs(rec - float(r.printed)) <= 0.51 * 10 ** (-int(r.decimals))
    res.append({"claim": r.claim, "printed": r.printed, "ledger_key": r.ledger_key, "ledger_value": float(v), "recomputed": rec, "pass": bool(ok)})
R = pd.DataFrame(res); R.to_csv(f"{OUT}/CLAIMS_CHECK.csv", index=False)
nf = int((~R["pass"]).sum())
S7 = f"{len(R)} claims checked; {len(R) - nf} matched the ledger at printed precision; {nf} did not."
if nf:
    S7 += "\n\n" + mdtable(R[~R["pass"]][["claim", "printed", "ledger_key", "recomputed"]])
# -- S8
va = pd.read_csv(find("verifier_a/verification_checks.csv")); vb = pd.read_csv(find("verifier_b/verification_checks_aggregate.csv"))
S8 = (f"Verifier A recomputed P1–P3 from saved history-level predictions and bank-P outcomes with independently written ranking, dose-matching and t-interval code, plus unit/sign/uniqueness checks: {int(va['pass'].sum())}/{len(va)} checks passed.\n\n"
      f"Verifier B recomputed P1–P5, 99% intervals, Holm-adjusted and exact sign-flip p values, gate net-harm counts and coverage, C4 contrasts and both adequacy-gate decisions from raw per-cohort rows without importing the analysis package: {int(vb['pass'].sum())}/{len(vb)} checks passed.\n\n"
      "Neither verifier re-ran the forward simulations or refitted learners; those steps are covered by the D0 parity and independent-reference checks (development) and by hash-pinned source in each kernel.")
fills = {"S2": S2, "S3": S3, "S4": S4, "S5a": S5a, "S5b": S5b, "S5c": S5c, "S7": S7, "S8": S8}
sup = DOCS["supplement.md"]
for k, v in fills.items():
    sup = sup.replace("{{" + k + "}}", v)
assert "{{" not in sup
man = DOCS["manuscript.md"]
open(f"{OUT}/manuscript.md", "w", encoding="utf-8").write(man); open(f"{OUT}/supplement.md", "w", encoding="utf-8").write(sup)
for f in glob.glob(f"{F1}/fig*.png") + glob.glob(f"{F1}/fig*.pdf") + glob.glob(f"{F1}/fig*_source.csv"):
    shutil.copy(f, OUT)

# -- render
import matplotlib
from pathlib import Path
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, CondPageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
fd = Path(matplotlib.get_data_path()) / "fonts/ttf"
for n, f in [("Body", "DejaVuSerif.ttf"), ("Body-Bold", "DejaVuSerif-Bold.ttf"), ("Body-Italic", "DejaVuSerif-Italic.ttf"), ("Body-BI", "DejaVuSerif-BoldItalic.ttf"),
             ("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, str(fd / f)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BI")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")
ST = {"body": ParagraphStyle("b", fontName="Body", fontSize=10, leading=14, spaceAfter=6),
      "title": ParagraphStyle("t", fontName="Body-Bold", fontSize=16, leading=21, spaceAfter=12),
      "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=6, keepWithNext=True),
      "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=10.8, leading=14, spaceBefore=8, spaceAfter=5, keepWithNext=True),
      "cell": ParagraphStyle("c", fontName="Sans", fontSize=7, leading=8.6),
      "cap": ParagraphStyle("cap", fontName="Body", fontSize=8.8, leading=11.8, spaceAfter=8),
      "bul": ParagraphStyle("bu", fontName="Body", fontSize=10, leading=14, leftIndent=14, bulletIndent=4, spaceAfter=2),
      "bul2": ParagraphStyle("bu2", fontName="Body", fontSize=10, leading=14, leftIndent=28, bulletIndent=18, spaceAfter=2),
      "ref": ParagraphStyle("r", fontName="Body", fontSize=8.8, leading=11.5, spaceAfter=4)}
def rich(t):
    s = html.escape(t, quote=False)
    s = re.sub(r"`([^`]+)`", r'<font face="Mono">\1</font>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s); s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s
LM, RM, TM, BM = 54, 50, 50, 46
def render(md, stem, header):
    path = f"{OUT}/{stem}.pdf"
    def deco(c, doc):
        w, h = A4; c.saveState(); c.setFont("Sans", 7); c.setFillColor(colors.HexColor("#606060"))
        c.drawString(LM, h - 28, header); c.drawRightString(w - RM, 26, str(doc.page)); c.drawString(LM, 26, "Draft — not submission-approved; simulated evidence only"); c.restoreState()
    doc = BaseDocTemplate(path, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM, title=header, author="[AUTHOR NAMES]")
    W = A4[0] - LM - RM
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(LM, BM, W, A4[1] - TM - BM, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=deco)])
    flow, inrefs = [], False
    blocks = re.split(r"\n\s*\n", md.strip()); i = 0
    while i < len(blocks):
        b = blocks[i].strip(); i += 1
        if b.startswith("# "):
            flow.append(Paragraph(rich(b[2:]), ST["title"])); continue
        if b.startswith("## "):
            inrefs = b[3:].strip() == "References"; flow.append(Paragraph(rich(b[3:]), ST["h2"])); continue
        if b.startswith("### "):
            flow.append(Paragraph(rich(b[4:]), ST["h3"])); continue
        if b.startswith("|"):
            lines = [l for l in b.splitlines() if l.strip()]
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]; rows = rows[:1] + rows[2:]
            ncol = len(rows[0]); lens = np.array([[len(r[j]) if j < len(r) else 0 for j in range(ncol)] for r in rows]).max(0).clip(10, 60).astype(float)
            widths = list(W * lens / lens.sum())
            data = [[Paragraph(rich(c), ST["cell"]) for c in r] for r in rows]
            tab = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            tab.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f4")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                     ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#60717b")), ("LINEBELOW", (0, -1), (-1, -1), .4, colors.HexColor("#60717b")),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
            flow += [tab, Spacer(1, 6)]
            if len(rows) < 12 and i < len(blocks) and not blocks[i].lstrip().startswith(("#", "!", "|")) and len(blocks[i]) < 600 and not blocks[i].lstrip().startswith("- "):
                pass
            continue
        m = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", b)
        if m:
            p = f"{OUT}/{m.group(2)}"; iw, ih = PILImage.open(p).size; sc = min(W / iw, 0.62 * (A4[1] - TM - BM) / ih)
            items = [Image(p, width=iw * sc, height=ih * sc, hAlign="CENTER"), Spacer(1, 4)]
            if i < len(blocks) and blocks[i].startswith("Figure "):
                items.append(Paragraph(rich(blocks[i].strip()), ST["cap"])); i += 1
            flow += [CondPageBreak(ih * sc + 80), KeepTogether(items)]; continue
        lines = b.splitlines()
        if all(re.match(r"\s*(- |\d+\. )", l) for l in lines):
            for l in lines:
                mm = re.match(r"(\s*)(- |(\d+)\. )(.*)", l); lvl = 1 if len(mm.group(1)) >= 2 else 0
                bullet = "•" if mm.group(2) == "- " else f"{mm.group(3)}."
                st = ST["ref"] if inrefs else (ST["bul2"] if lvl else ST["bul"])
                flow.append(Paragraph(rich(mm.group(4)), st, bulletText=None if inrefs else bullet) if not inrefs else Paragraph(rich(l.strip()), st))
            flow.append(Spacer(1, 4)); continue
        text = " ".join(l.strip() for l in lines)
        st = ST["ref"] if inrefs else (ST["cap"] if text.startswith("Figure ") else ST["body"])
        flow.append(Paragraph(rich(text), st))
    doc.build(flow); return path
hdr = "Learning whom to stimulate in closed-loop optogenetics"
pdfs = [render(man, "manuscript", hdr), render(sup, "supplement", hdr + " — Supplementary information")]

# -- LaTeX sources (pandoc), compiled by authors with any LaTeX engine (xelatex recommended for Unicode)
try:
    import pypandoc
    for stem in ("manuscript", "supplement"):
        pypandoc.convert_file(f"{OUT}/{stem}.md", "latex", outputfile=f"{OUT}/{stem}.tex", extra_args=["--standalone", "-V", "geometry:margin=2.2cm", "-V", "mainfont=DejaVu Serif"])
    LATEX = "written"
except Exception as ex:
    LATEX = f"failed: {ex}"
print("LaTeX:", LATEX)
import fitz
pages = {}
os.makedirs(f"{OUT}/page_previews", exist_ok=True)
for p in pdfs:
    d = fitz.open(p); stem = os.path.basename(p)[:-4]; pages[stem] = d.page_count
    for k, pg in enumerate(d):
        pg.get_pixmap(dpi=70).save(f"{OUT}/page_previews/{stem}_p{k+1:02d}.png")
    text = "".join(pg.get_text() for pg in d)
    open(f"{OUT}/{stem}_extracted.txt", "w", encoding="utf-8").write(text)
man_hash = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if os.path.isfile(f"{OUT}/{f}")}
json.dump({"kernel": KERNEL_SLUG, "main_sha256": MAIN_SHA256, "ledger_kernel": LED["kernel"], "ledger_main_sha256": LED["main_sha256"],
           "latex": LATEX, "claims_checked": len(R), "claims_failed": nf, "pages": pages, "files": man_hash}, open(f"{OUT}/R1_MANIFEST.json", "w"), indent=1)
print("R1 COMPLETE claims_failed=", nf, pages)
