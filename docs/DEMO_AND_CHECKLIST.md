# Demonstration and final checklist

## 8-10 minute demonstration
1. **Problem (1 min):** fixed weights ignore changing model skill.
2. **Overview page (1 min):** satellite map, data, models, locations, ERA5 is a reanalysis.
3. **Clusters (2 min):** distribution, PCA, one situation's weather, region and season shares.
4. **Evaluation (2 min):** four algorithms, selection rule, silhouette, skill separation, stability.
5. **Model performance (1 min):** heatmap; point to one clear winner and one unclear case.
6. **Global then adaptive blending (2 min):** weights, test MAE, confidence interval, verdict.
7. **Explorer (30 s):** one location and date.
8. **Close:** limitations and future work.

Say what your results show, even if adaptive blending does not win.
Wake the online app beforehand and keep the local version ready as a backup.

## Before submission
- [ ] `python -m pytest` passes
- [ ] `downloader --check` passed
- [ ] `run_pipeline.py` finished with `ALL DONE`
- [ ] Five CSV files exist in `data/processed`
- [ ] `reports/tables/evaluation_summary.csv` read and understood
- [ ] Missing-value and dropped-case counts reviewed
- [ ] Cluster names make physical sense when compared with `cluster_profiles.csv`
- [ ] Dashboard: all 8 menu pages open; no synthetic-data banner
- [ ] Screenshots captured; report and slides rebuilt
- [ ] Report read from start to end and edited in your own words where required
- [ ] Table of contents added in Word if required (References → Table of Contents)
- [ ] Compared with your professor's PDF and university template
- [ ] References opened and checked
- [ ] Viva answers practised with your own numbers
- [ ] GitHub pushed; online app tested
