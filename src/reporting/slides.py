"""STEP 10 - Build the 12-slide presentation from the actual results.

Output: reports/INT396_Presentation.pptx
Command: python -m src.reporting.slides
"""
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src import config
from src.reporting import content as C
from src.utils import VARIABLE_INFO, get_logger, load_json, read_table

NAVY, BLUE, WHITE, RED = RGBColor(0x14, 0x23, 0x2E), RGBColor(0x0B, 0x6E, 0x99), RGBColor(255, 255, 255), RGBColor(0xC0, 0, 0)


class Deck:
    def __init__(self, synthetic):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.synthetic = synthetic

    def slide(self, title):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        bar = slide.shapes.add_shape(1, 0, 0, self.prs.slide_width, Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        self.text(slide, [title], 0.5, 0.18, 12.3, 0.7, 28, WHITE, bold=True)
        if self.synthetic:
            self.text(slide, ["SYNTHETIC TEST DATA – NOT REAL RESULTS"], 0.5, 7.0, 8, 0.4, 14, RED, bold=True)
        return slide

    def text(self, slide, lines, x, y, w, h, size=18, colour=NAVY, bold=False, bullet=False):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        frame.word_wrap = True
        for i, line in enumerate(lines):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.text = ("•  " if bullet else "") + line
            paragraph.space_after = Pt(8)
            paragraph.font.size, paragraph.font.bold = Pt(size), bold
            paragraph.font.color.rgb = colour

    def picture(self, slide, path, x, y, w, h):
        """Fit an image inside a box without distorting it."""
        if not path.exists():
            return
        width, height = Image.open(path).size
        scale = min(w / width, h / height)
        slide.shapes.add_picture(str(path), Inches(x + (w - width * scale) / 2), Inches(y),
                                 Inches(width * scale), Inches(height * scale))

    def table(self, slide, rows, x, y, w, size=13, widths=None):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.35 * len(rows)))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = shape.table.cell(i, j)
                cell.text = str(value)
                cell.text_frame.word_wrap = True
                cell.text_frame.paragraphs[0].font.size = Pt(size)
        if widths:
            for j, width in enumerate(widths):
                shape.table.columns[j].width = Inches(width)


def build():
    f = C.findings()
    info, summary = f["info"], f["summary"]
    figures = config.figures_dir()
    shots = sorted((config.root() / "reports" / "screenshots").glob("*.png"))
    d = Deck(C.is_synthetic())

    s = d.slide("INT396 – Unsupervised Learning")
    d.text(s, [C.TITLE], 0.8, 1.8, 11.7, 1.6, 40, BLUE, bold=True)
    d.text(s, [f"{k}: {v}" for k, v in C.STUDENT[:7]], 0.8, 3.7, 11.5, 3.0, 18)

    s = d.slide("Problem and objectives")
    d.text(s, [C.PROBLEM], 0.6, 1.4, 12, 1.5, 19)
    d.text(s, C.OBJECTIVES, 0.6, 3.1, 12, 3.8, 18, bullet=True)

    s = d.slide("Architecture")
    d.picture(s, figures / "architecture.png", 0.5, 1.25, 12.3, 5.7)

    s = d.slide("Data pipeline")
    d.picture(s, figures / "data_pipeline.png", 0.4, 1.25, 7.2, 5.7)
    d.text(s, [f"Models: {', '.join(summary['models'])}", "Reference: ERA5 reanalysis (not station observations)",
               f"{summary['locations']} locations in 5 regions", f"{summary['first_date']} to {summary['last_date']}",
               f"{summary['cases_kept']:,} location-date-lead cases", "Chronological train / validation / test split"],
           7.9, 1.6, 5, 4.8, 19, bullet=True)

    s = d.slide("Clustering workflow")
    d.picture(s, figures / "clustering_workflow.png", 0.4, 1.25, 7.4, 5.7)
    d.text(s, [f"{len(info['features'])} forecast-only features", "No reference values or errors as inputs",
               "Selection rule fixed before seeing results", "Skill is analysed only after clustering"],
           8.1, 1.8, 4.7, 4.5, 20, bullet=True)

    s = d.slide("Algorithm comparison")
    comparison = read_table("clustering_comparison")
    rows = [["Algorithm", "Clusters", "Silhouette", "Davies-Bouldin", "Calinski-H.", "Stability", "Noise", "Selected"]]
    rows += [[r.algorithm, r.n_clusters, f"{r.silhouette:.3f}", f"{r.davies_bouldin:.3f}", f"{r.calinski_harabasz:.0f}",
              "–" if r.stability_ari != r.stability_ari else f"{r.stability_ari:.3f}", f"{r.noise_share:.0%}",
              "YES" if r.selected else ""] for r in comparison.itertuples()]
    d.table(s, rows, 0.5, 1.35, 12.3, 14)
    d.picture(s, figures / "cluster_selection.png", 1.5, 3.4, 10.3, 3.5)

    s = d.slide("Discovered weather situations")
    d.picture(s, figures / "pca_selected.png", 0.3, 1.4, 8.2, 5.4)
    profile = read_table("cluster_profiles")
    d.table(s, [["ID", "Situation", "Share"]] + [[r.cluster, r.label, f"{r.percent:.1f}%"] for r in profile.itertuples()],
            8.6, 1.4, 4.5, 11, [0.5, 3.0, 1.0])

    s = d.slide("Model behaviour by situation (test)")
    best = read_table("best_model_by_cluster")
    best = best[(best["split"] == "test") & (best["cluster"] >= 0)].copy()
    best["text"] = best["best_model"] + best["clear_winner"].map({True: " *", False: ""})
    wide = best.pivot(index="cluster", columns="variable", values="text").reindex(columns=list(VARIABLE_INFO))
    rows = [["Cluster"] + [VARIABLE_INFO[v][0].split(" (")[0] for v in wide.columns]]
    rows += [[c] + list(wide.loc[c].fillna("–")) for c in wide.index]
    d.table(s, rows, 0.5, 1.5, 12.3, 14)
    d.text(s, ["Lowest-MAE model. * = 95% block-bootstrap interval shows a clear lead over the runner-up."]
           + f["changing"][:4], 0.5, 4.6, 12.3, 2.4, 15, bullet=True)

    s = d.slide("Required evaluation metrics")
    table = read_table("evaluation_summary")
    d.table(s, [list(table.columns)] + table.values.tolist(), 0.4, 1.35, 12.5, 12, [3.4, 2.5, 6.6])

    s = d.slide("Global vs adaptive blending (test)")
    d.picture(s, figures / "blend_comparison.png", 0.3, 1.2, 9.0, 5.7)
    d.text(s, [f["global"], f["verdict"], f["reasons"][0]], 9.4, 1.5, 3.7, 5.3, 15, bullet=True)

    s = d.slide("Forecaster dashboard")
    if shots:
        chosen = [p for p in shots if "Clusters" in p.name or "Adaptive" in p.name] or shots
        for i, path in enumerate(chosen[:2]):
            d.picture(s, path, 0.35 + i * 6.4, 1.6, 6.2, 5.0)
    else:
        d.text(s, ["Eight pages: overview, clusters, model performance, evaluation, global blend, adaptive blend, "
                   "weather explorer, about.", "Live demonstration: streamlit run app.py",
                   "Loads saved models and data; no retraining at start-up."], 0.8, 2.0, 11.5, 4, 24, bullet=True)

    s = d.slide("Conclusion and future scope")
    d.text(s, [f"{info['n_clusters']} situation groups ({info['algorithm']}), silhouette {info['silhouette']:.3f}, "
               f"stability {info['stability_ari']:.3f}", f["separation"], f["verdict"]], 0.6, 1.4, 12, 2.6, 19, bullet=True)
    d.text(s, ["Limitations: ERA5 reference (possible ECMWF advantage), short archive, selected cities, daily values"],
           0.6, 4.0, 12, 0.8, 18, bullet=True)
    d.text(s, ["Future scope"], 0.6, 4.8, 12, 0.5, 20, BLUE, bold=True)
    d.text(s, C.FUTURE[:4], 0.6, 5.3, 12, 1.8, 17, bullet=True)

    path = config.root() / "reports" / "INT396_Presentation.pptx"
    d.prs.save(path)
    return path


def run(cfg=None):
    path = build()
    get_logger("slides").info("Presentation saved: %s (%d slides)", path, len(Presentation(path).slides))


if __name__ == "__main__":
    run()
