"""STEP 7 - The mandatory metric summary table: Metric | Result | Interpretation.

The wording is generated from the actual numbers.

Command: python -m src.evaluation.summary
"""
import pandas as pd

from src import config
from src.utils import VARIABLE_INFO, get_logger, load_json, read_table, save_table


def silhouette_text(value):
    if value >= 0.5:
        return "Clusters are clearly separated."
    if value >= 0.25:
        return "Moderate structure: clusters are recognisable but overlap."
    if value > 0:
        return "Weak structure: weather changes gradually, so clusters overlap strongly."
    return "No meaningful separation."


def stability_text(value):
    if value >= 0.8:
        return "Highly stable: almost the same groups appear from different samples."
    if value >= 0.6:
        return "Reasonably stable under subsampling."
    return "Unstable: treat individual cluster boundaries with caution."


def variable_names(frame):
    return ", ".join(VARIABLE_INFO[v][0].split(" (")[0].lower() for v in frame["variable"])


def run(cfg=None):
    cfg = cfg or config.load_config()
    info = load_json(config.models_dir() / "cluster_info.json")
    separation = read_table("skill_separation")
    test = separation[separation["split"] == "test"]
    significant = test[test["significant_5pct"]]
    if len(significant):
        text = (f"On unseen test data, relative model skill differs between clusters more than chance for "
                f"{len(significant)} of {len(test)} variables ({variable_names(significant)}).")
    else:
        text = ("On unseen test data, no variable shows a skill difference between clusters that survives "
                "the block-permutation test with Holm correction.")
    comparison = read_table("blend_comparison_test")
    adaptive = comparison[(comparison["method"] == "Adaptive blend") & (comparison["compared_with"] == "Global blend")]
    counts = adaptive["verdict"].value_counts().to_dict()
    rows = [
        ("Silhouette Score (train)", f"{info['silhouette']:.3f}", silhouette_text(info["silhouette"])),
        ("Silhouette Score (test)", f"{info['silhouette_test']:.3f}", silhouette_text(info["silhouette_test"])),
        ("Davies-Bouldin Index", f"{info['davies_bouldin']:.3f}", "Lower is better (0 is ideal)."),
        ("Calinski-Harabasz Index", f"{info['calinski_harabasz']:.1f}", "Higher is better; compare only on the same data."),
        ("Between-cluster skill separation (test, mean over variables)", f"{test['skill_separation'].mean():.4f}", text),
        ("Between-cluster skill separation (test, largest)",
         f"{test['skill_separation'].max():.4f} ({test.loc[test['skill_separation'].idxmax(), 'variable']})",
         f"Typical shift in relative model error between clusters; shuffled-label average is "
         f"{test.loc[test['skill_separation'].idxmax(), 'shuffled_mean']:.4f}."),
        ("Clustering stability (mean ARI)", f"{info['stability_ari']:.3f} ± {info['stability_std']:.3f}",
         stability_text(info["stability_ari"])),
        ("Adaptive vs global blend (test)",
         f"better: {counts.get('significantly better', 0)}, no clear difference: {counts.get('no clear difference', 0)}, "
         f"worse: {counts.get('significantly worse', 0)}",
         "Number of variables, judged by a 95% weekly block-bootstrap interval of the MAE difference."),
    ]
    frame = pd.DataFrame(rows, columns=["Metric", "Result", "Interpretation"])
    save_table(frame, "evaluation_summary")
    get_logger("summary").info("\n%s", frame.to_string(index=False))
    return frame


if __name__ == "__main__":
    run()
