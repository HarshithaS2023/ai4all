# What Kind of Place Is Your County?

This project sorts 3,128 US counties across 49 states and DC into a handful of types, using 16 social vulnerability measures plus how much money kids raised poor in a place go on to earn as adults. Then it spends most of its energy on a harder question. Are those groups real, or just an artifact of what somebody decided to measure? Built with K-Means, hierarchical validation and a random forest, in Python with scikit-learn and Streamlit.

I go to school at UIUC, where the gap between Downtown Champaign and Campus Town is impossible to miss. So it was a genuinely fun surprise when the model decided that **Champaign County Illinois** is most like **Ingham County Michigan, Alachua County Florida, Tippecanoe County Indiana, Johnson County Iowa, and Charlottesville City Virginia**. Every single one is a college town. They sit an average of 377 miles from Champaign, and 579 miles from each other. Nobody told this thing that universities exist. It worked that out from poverty rates, housing, and age structure alone.

![Four types of US county](figures/4_cluster_map.png)

**[Go try it](https://ai4allcountycluserting.streamlit.app/)**. Uncheck any measure in the sidebar and the model refits right in front of you. Turn off Minority and Limited English and watch how little actually moves.

### What The Mobility Number Means

Take every child whose parents earned at the 25th percentile nationally. Follow them to ages 31 to 37. Ask where their own household income lands as a percentile. Average that across everyone raised in a county and you get one number for the place.

It is a rank, not dollars, always between 0 and 1. A county at 0.50 raised poor kids who ended up dead average. At 0.30 they mostly stayed near the bottom.

| | Value | Where |
|---|---|---|
| Lowest county | 0.154 | Yakutat City and Borough, Alaska |
| Champaign County IL | 0.403 | Type 2, Costly big metros |
| National average | 0.430 | |
| Highest county | 0.688 | Harding County, South Dakota |

Worst county to best is 53 percentile points in where a poor kid ends up, but the extremes are lonely. The middle 90% of counties are packed between 0.345 and 0.550, a band about a fifth of a point wide. That is why a 0.08 gap between two types is far bigger than it looks. It covers roughly 40% of the range almost every county actually lives in, or about 1.3 standard deviations. Champaign sits under the national average, which is a useful reminder that a county full of university is not automatically a county that lifts its own poor kids.

---

## Problem Statement

Public health and anti poverty programs usually rank counties worst to best and send help down the list. A ranking tells you *who* is struggling. It has nothing to say about *what kind* of trouble they are in.

That difference decides whether an intervention lands. A rural county where a third of homes are mobile homes and a quarter of adults have a disability needs something completely different from a coastal metro where families are priced out of housing they could otherwise reach. Call both of them "high need" and you have thrown away the one piece of information that would tell you what to send.

The stakes here are pretty concrete. Where a child grows up measurably changes what they earn later, and county level funding decisions get made every budget cycle with a ranking as the input. If grouping counties by *kind* turns out to be more useful than ordering them by severity, that is a change an agency could adopt tomorrow.

There is a second problem sitting underneath the first one, and honestly it is the one this project spends most of its time on. Any grouping is a function of what you decided to measure in the first place. The Social Vulnerability Index counts minority status as a component of vulnerability. Hand that to a clustering algorithm and it will hand back a group defined by race, which a human then gives a name to. The question worth answering was whether these groups track material conditions or ethnicity, so the project includes an experiment that could easily have been embarrassing.

## Key Results

1. **Four types of American county fell out of the data**, numbered by mean upward mobility so that Type 1 is always the lowest.

   | Type | Counties | Mean mobility | What stands out (z-scores) |
   |---|---|---|---|
   | **1. Rural hardship** | 987 | 0.390 | Mobile homes +1.0, disability +0.9, poverty +0.9 |
   | **2. Costly big metros** | 630 | 0.412 | Multi-unit housing +1.2, housing cost burden +0.8 |
   | **3. Immigrant gateways** | 196 | 0.422 | Limited English +2.4, crowded housing +2.3, minority +2.0 |
   | **4. Comfortable America** | 1,315 | 0.470 | Mobility +0.6, minority -0.6 |

2. **The two demographic features improved cluster separation by 0.001.** Refitting without minority share and limited English moved silhouette from 0.155 to 0.156, and 67% of counties kept the type they already had (adjusted Rand index 0.735). Statistically those two columns did nothing at all. What they bought was the *name* that got written on the group.

3. **Sixteen vulnerability measures predict 60% of the variance in upward mobility.** A random forest on a held out 20% test set reached R² 0.600, MAE 0.0281, and RMSE 0.0394. That beats linear regression by ten points of R², which says the relationships are not straight lines. Unemployment on its own carries 26% of the predictive weight.

4. **The 40% the model misses is where the interesting stuff lives.** RMSE runs 1.40 times MAE, meaning a small number of counties get missed badly. Ranking counties by how far they beat their own prediction surfaces Stearns County MN, Ector County TX, and Starr County TX as places doing noticeably better for their poor kids than their conditions would suggest. A severity ranking buries every one of them somewhere in the middle.

5. **Four statistical tests for the number of clusters gave four different answers** (silhouette 2, Calinski-Harabasz 2, Davies-Bouldin 9, elbow 3). The project runs 4 anyway and explains why below. Ward hierarchical clustering, which never sees K at all, does not settle it either. Its widest gap is at two groups, not four, and it only agrees with the K-Means grouping moderately once you cut it at four.

6. **[A live interactive version](https://ai4allcountycluserting.streamlit.app/)** lets anybody refit the model themselves. Every checkbox drops a measure and redraws the map, so the claim that these groups depend on what got measured is something you can go test rather than something you have to take on faith.

## Methodologies

**Type of learning.** Unsupervised clustering, with a supervised regression bolted on afterwards as a sanity check.

| Method | Inputs | Output | Why it is here |
|---|---|---|---|
| **K-Means** | 16 SVI measures plus mobility, standardized | one type label per county | Centroids read directly as a profile |
| **PCA** | the same 17 standardized features | 2 components | Only used to draw clusters in 2-D |
| **Ward hierarchical** | the same 17 features | dendrogram | An independent read on the structure, built without ever using K |
| **Random forest** | the 16 SVI measures only | predicted mobility plus importances | Do the inputs predict the outcome at all? |

Every feature gets standardized to mean 0 and standard deviation 1 before clustering. K-Means measures straight line distance, so raw percentages would let whichever column happened to have the widest range quietly run the whole show. Clusters then get renumbered by mean mobility after fitting, which keeps Type 1 as the lowest mobility group on every single run no matter what order K-Means felt like assigning its labels in.

**Why K-Means, and what it costs.** The centroids *are* the answer. Each one reads as a profile of a kind of place, and a method that produced better separated but uninterpretable groups would have been useless here. On the other side of the ledger, K-Means assumes clusters are round and roughly the same size, which county data is definitely not. It forces every county into some group, so there is no \"this place is unlike anything else\" option. K gets picked by a person rather than learned. And the whole thing sits at the mercy of feature selection and scaling, which is exactly the weakness the bias probe goes after.

**Choosing K.** Follow the four tests to the letter and they send you three different directions. Silhouette and Calinski-Harabasz both point at K=2. The elbow points at K=3. Davies-Bouldin points all the way out at K=9. No value of K wins on every test, so treating this as a rule to obey does not actually settle anything.

Each test is asking its own question, which is exactly why they disagree.

| Test | What it actually measures | Wants |
|---|---|---|
| **Silhouette** | How much closer the average county sits to its own group than to the nearest rival group, scored from -1 to 1 | higher |
| **Calinski-Harabasz** | How much of the total spread in the data sits between the groups rather than inside them | higher |
| **Davies-Bouldin** | How badly each group overlaps with whichever neighbour it resembles most, averaged over all of them | lower |
| **Elbow (inertia)** | Total squared distance from every county to its own group centre, which always falls as K rises, so the signal is where it stops falling fast | the bend |

Reading all four together is a different exercise, closer to art than arithmetic.

| K | Inertia | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---|---|---|---|
| 2 | 43,580 | **0.2179** | **688.3** | 1.9091 |
| 3 | 39,124 | 0.1829 | 561.2 | 1.8685 |
| **4** | **36,011** | **0.1549** | **496.4** | **1.7353** |
| 5 | 33,862 | 0.1271 | 445.3 | 1.8711 |
| 6 | 31,715 | 0.1307 | 422.5 | 1.6901 |
| 7 | 30,215 | 0.1269 | 395.3 | 1.7491 |
| 8 | 28,943 | 0.1263 | 373.2 | 1.6762 |
| 9 | 27,727 | 0.1175 | 357.8 | **1.6550** |
| 10 | 26,848 | 0.1068 | 339.7 | 1.6918 |

Read the K=4 row across instead of one column at a time. Inertia is still inside its bend and K=4 is the second sharpest turn in the sweep. Silhouette and Calinski-Harabasz are both third highest of the nine. Davies-Bouldin hits a genuine local minimum, under K=3 and under K=5.

K=4 wins nothing outright. It is the only value that holds up on all four at once, which no single-test winner manages. K=2 takes the best silhouette and the worst Davies-Bouldin in the whole sweep. K=9 takes the best Davies-Bouldin and nearly the worst silhouette. On top of that, K=2 splits counties into doing fine and not doing fine, which is the same ranking this project set out to escape, and K=9 makes groups too small to fund.

![Choosing K](figures/2_optimal_k_tests.png)

Ward hierarchical clustering is a second opinion that never sees K, and it came back mixed. Its clearest break is at two groups, with 45.5 units of empty tree before the final merge. The four way cut has 3.2 units under it, fourth widest of the options, sitting in a crowded stretch where the gaps under five, four and three groups all fall within four units of each other.

So the dendrogram does not vote for four. What it does show is moderate agreement once cut there, at an adjusted Rand index of 0.43. Immigrant gateways is the group that travels best between the two methods, though even it is not a clean match. Ward finds 177 counties where K-Means finds 196, and 127 of them are the same counties, so about two thirds of the group holds and the rest scatters. Ward's real disagreement is bigger than that. It lumps 94% of Comfortable America together with 44% of Rural hardship into one group of 1,794. Four is a choice, not a seam the data insists on.

![Dendrogram](figures/5_dendrogram.png)

**Evaluating the clusters.** Silhouette, Calinski-Harabasz, and Davies-Bouldin all run across K=2 through 10, alongside a visual sweep of the same counties clustered at every K from 2 to 7. The sweep is the honest version of the argument. You can watch the groups hold together as K climbs and then start splitting hairs.

![K sweep](figures/1_k_sweep_grid.png)

Each type then becomes a profile of z-scores, which is more or less the entire model in one picture.

![The types](figures/3_combined_cluster_profiles.png)

**A check the model never saw.** The NCHS urban-rural code is in the dataset but is not a clustering input, so nothing about it could have influenced where the group boundaries landed. If the types are picking up something real, they should still separate on it.

| Type | Mean NCHS code | Share in a large metro (code 1 or 2) | Share metropolitan (codes 1 to 4) |
|---|---|---|---|
| 1. Rural hardship | 5.11 | 5% | 23% |
| 2. Costly big metros | 3.23 | 33% | 80% |
| 3. Immigrant gateways | 4.63 | 14% | 33% |
| 4. Comfortable America | 4.91 | 11% | 29% |

The scale runs from 1 for a large central metro to 6 for rural non core, and NCHS treats codes 1 through 4 as metropolitan and 5 and 6 as not. Costly big metros comes out as the most urban group by a wide margin, 80% metropolitan against 23% for Rural hardship, and it is the only type where most counties sit in a metro area at all. That is the outside evidence that those two names describe something rather than just sounding good. It is the only external validation in the project.

The other two types are the honest caveat. Immigrant gateways and Comfortable America land at 33% and 29% metropolitan, close enough that this check says nothing useful about either of them.

**Evaluating the supervised model.** An 80/20 train test split, scored only on data the model never got to see.

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear regression | 0.503 | 0.0323 | 0.0439 |
| **Random forest** | **0.600** | **0.0281** | **0.0394** |

![Model evaluation](figures/6_model_evaluation.png)

RMSE comes out 1.40 times MAE. Because RMSE squares errors before averaging, that gap says the model is not uniformly a little bit wrong. It is close on most counties and badly off on a few. Those few are exactly what the next figure is built out of.

**Finding the counties that beat their odds.** Predictions here come from cross validation, so no county ever gets scored by a model that trained on it, and then everything gets ranked by residual. Counties under 50,000 people are left out because their mobility estimates rest on too few children to trust.

![Resilience](figures/7_resilience.png)

**Where the two models meet.** The residual is the bridge. Averaging it inside each type asks whether a whole kind of place beats or misses what its conditions predict.

| Type | Predicted | Actual | Residual | Counties above their prediction |
|---|---|---|---|---|
| 1. Rural hardship | 0.396 | 0.390 | -0.0061 | 40% |
| 2. Costly big metros | 0.415 | 0.412 | -0.0023 | 46% |
| 3. Immigrant gateways | 0.410 | 0.422 | **+0.0120** | **61%** |
| 4. Comfortable America | 0.464 | 0.470 | +0.0056 | 52% |

Immigrant gateways is the standout. It carries the heaviest vulnerability load of any type and its kids still beat the prediction. Rural hardship misses low. Both hold when small counties are excluded, at +0.0079 and -0.0109.

Comfortable America does not hold, and it is worth saying so. Drop everything under 50,000 people and its residual flips from +0.0056 to -0.0124, with only a third of what is left beating its prediction. The positive number in that table is coming from small counties. Whatever is going right in that type is not going right in its cities.

Tree models shrink toward the mean, which would fake exactly this by handing positive residuals to every low prediction. The correlation between prediction and residual is +0.02 and there is no drift across quintiles, so shrinkage does not explain it. Something the 16 measures miss is happening in those counties.

One caveat. Mobility is a clustering input and the forest's target at the same time, so the types are partly defined by what the forest predicts. The forest never sees a cluster label, so the comparison stands, but the two models are not fully independent.

**Testing the project's own bias.** The entire pipeline gets refit without minority share and limited English, and then the difference gets measured.

![Bias probe](figures/8_bias_probe.png)

| | All 17 measures | Two demographic measures removed |
|---|---|---|
| Silhouette | 0.155 | **0.156** |
| Counties keeping their type | | **66.8%** |
| Adjusted Rand index vs original | | **0.735** |

Immigrant gateways does not disappear when the demographic columns come out. It moves. 77% of those 196 counties regroup into the second column of the right hand panel above, a group of 236 defined by crowded housing (+1.8), being uninsured (+1.8), and single parenthood (+1.6). The same places, described by what they are up against instead of by who lives there.

It shifts columns because types get renumbered by mean mobility on every fit, and the regrouped version sits at 0.400 while the costly metros group sits at 0.410. So the group that was third is now second. Worth knowing before comparing the two panels position by position, since they are sorted independently.

### How AI/ML Can Amplify or Mitigate Bias Here

There are three places bias gets into this pipeline, and the algorithm is not any of them.

**What got measured.** SVI counts minority status as a component of vulnerability, and CDC has defensible reasons, since these communities really do face compounded barriers during a disaster. But K-Means has no idea *why* a column is in front of it. Standardizing gave all 17 features equal variance, quietly announcing that a county's minority share matters exactly as much as its unemployment rate. Nobody decided that. It was the default.

**What the result got called.** The model outputs the integer 2. \"Immigrant gateways\" came from a person. The probe shows that group is actually held together by crowded housing and lack of insurance, so a truer name is closer to \"high deprivation young metros.\" The first name that came to mind described who lives there rather than what they are up against, and a policymaker would walk away with a different idea about cause.

**What somebody might do with it.** Allocating resources by type means every county in a group gets treated identically. Aggregation bias is easy to list as a caveat. Acting on these clusters turns it into a mechanism.

**Mitigation is the whole reason the probe exists.** A disclaimer would have been easy and worthless, so instead there is a test whose result could have gone badly. It partly did. A third of counties change type once the demographic features come out, so they are not inert. But separation does not improve at all, so there is no performance argument for keeping them. In the live app, the checkboxes that reproduce this are the first thing anyone sees.

**The case for doing this.** Typing instead of ranking lets you notice that Type 3 carries high vulnerability *and* better than expected mobility, so copying an intervention from Type 4 into Type 1 might be exactly wrong. The residual ranking points at specific counties doing something right, and a severity ranking cannot even ask that.

**The case against.** Four labels over 3,128 counties is a lot of forgetting. "Comfortable America" holds 1,315 counties and plenty of them are not. A cluster label is a stereotype with a confidence interval nobody prints.

### Limitations

- **Mobility is historical.** It tracks people aged 31 to 37 in 2014 and 2015, so they grew up in the 1980s and 1990s. The vulnerability measures and urban-rural codes are current, which means a county that was rural then and exurban now carries today's label next to yesterday's outcome.
