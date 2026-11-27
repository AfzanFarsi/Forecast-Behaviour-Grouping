# Viva questions and answers

Where an answer says *"quote your value"*, read it from `reports/tables/evaluation_summary.csv`
or the dashboard. Never quote a number you did not generate.

**1. Why is this an unsupervised learning problem?**
No one has labelled each day with a "weather situation type". The algorithm must find groups from the data itself.

**2. Why is clustering necessary?**
It turns many weather variables into a few situations, so we can ask which model works best in each one.

**3. What is one data point?**
One location, one date and one lead day, described by daily forecast features.

**4. Which features are used and why?**
Heat, moisture, rain, wind, pressure, cloud, model disagreement and season, because they describe the situation. See `feature_selection.csv`.

**5. Why not use ERA5 values or errors as features?**
That is leakage: they are unknown when the forecast is made, and clustering on errors would force clusters to differ in skill.

**6. Why exclude location and lead time from clustering?**
Otherwise clusters could become a map or a lead-time list. They are reported for each cluster instead.

**7. Why use anomalies?**
Surface pressure depends mainly on altitude. An anomaly compares a value with normal for that place and month.

**8. Why scale features?**
Distance methods would be dominated by large-number variables. Standardising gives mean 0 and standard deviation 1.

**9. How are outliers handled?**
Real extremes stay in the data. Only clustering inputs are clipped to training percentiles. Rain is log transformed.

**10. How does K-Means work?**
Choose k centres, assign each point to the nearest, move centres to the mean, repeat. It minimises within-cluster squared distance.

**11. How does agglomerative clustering work?**
Every point starts alone; the two clusters whose merger raises variance least (Ward) are joined repeatedly.

**12. How does DBSCAN work and what is noise?**
It connects dense neighbourhoods defined by eps and min_samples. Points in no dense area are noise (-1). It can struggle in many dimensions or with varying density.

**13. What is a Gaussian Mixture Model?**
It assumes data come from several Gaussian shapes and gives each point a probability for each. BIC helps compare sizes.

**14. How did you choose the algorithm and number of clusters?**
A rule fixed in advance: size and noise limits, stability, then average rank on silhouette, Davies-Bouldin, Calinski-Harabasz and stability. *Quote your selected row and explain why it ranked best.* If it is K-Means, it won the comparison; it was not assumed.

**15. What is the elbow method?**
Plot K-Means inertia against k and look for where improvement slows. It is a visual guide only.

**16. What does the silhouette score mean?**
For each point it compares closeness to its own cluster with closeness to the next one. Near 1 is well separated, near 0 overlapping, negative is probably misplaced. *Quote yours.* Weather is continuous, so modest values would not be surprising.

**17. What are Davies-Bouldin and Calinski-Harabasz?**
Davies-Bouldin measures similarity between each cluster and its closest rival (lower better). Calinski-Harabasz is between-cluster over within-cluster variance (higher better).

**18. What is clustering stability?**
Whether similar groups appear when the data change slightly. We refit on 80% of weeks many times.

**19. What is the Adjusted Rand Index?**
It compares two groupings by looking at pairs of points, corrected for chance. 1 is identical, about 0 is random. Renaming clusters does not change it.

**20. What is between-cluster skill separation?**
How much each model's error *relative to the other models* changes from cluster to cluster. 0 means no change.

**21. How do you know it is not chance?**
We shuffle weekly blocks of cluster labels many times and see how often chance gives an equally large value; Holm correction handles six variables.

**22. Why use weekly blocks?**
Neighbouring days and nearby cities are related. Treating every row as independent would overstate certainty.

**23. A p-value is significant. Does that prove weather situation causes the difference?**
No. Season or region may explain part of it, and the effect may be small.

**24. Explain MAE, RMSE, bias and correlation.**
Average size of error; error that penalises large misses; average signed error; how well forecast and reference move together.

**25. What are POD, FAR and CSI?**
Share of rain events detected; share of rain forecasts that were false; hits divided by all hits, misses and false alarms.

**26. How are global weights calculated?**
Inverse of each model's error, raised to a power chosen on validation data, normalised to 1. One set per variable.

**27. What are the limits of fixed global blending?**
It cannot react when a model's skill changes with weather, season or region.

**28. How does adaptive blending work?**
Find the cluster from the new forecasts, then use that cluster's weights, shrunk towards global weights.

**29. What is shrinkage?**
Mixing cluster weights with global weights; clusters with fewer days rely more on global weights, which reduces overfitting.

**30. How did you avoid test leakage?**
Chronological split. Clusters use the first year, settings the validation months, and the test year changes no weight; a test in the code checks this.

**31. What if adaptive blending is not better?**
It is a valid result. Possible reasons: similar model ranking everywhere, overlapping clusters, changes between years, or mild inverse-error weights. *Give your evidence.*

**32. Why is a blend often better than one model?**
Different errors partly cancel. It is not guaranteed.

**33. Is ERA5 the truth?**
No. It is a reanalysis combining a model with observations, produced by ECMWF, so it may favour ECMWF forecasts.

**34. Why the Previous Runs API?**
It provides forecasts made a known number of days earlier. The Historical Forecast API series has no single lead time.

**35. How does this solve SIH26081?**
It provides the chain: multiple forecast sources → situation discovery → situation-wise skill → fixed and adaptive blends → forecaster dashboard. It is a prototype, and it uses no AI weather model in the default setup, which is a stated limitation.

**36. What would you improve next?**
Station observations, AI forecast models, more years, upper-air features, probabilistic blending.
