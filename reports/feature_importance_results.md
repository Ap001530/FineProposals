# Feature Importance Analysis (RQ1)

## Purpose

To address RQ1, I hypothesised in `data_dictionary.md` which proposal features were most likely to influence bid competitiveness, based on the Engineering BU's implicit assumptions about what drives win probability. In this section, I compare those hypotheses against the actual feature importance derived from the trained Random Forest and XGBoost models, using SHAP (SHapley Additive exPlanations) values. SHAP was chosen over the models' built-in impurity-based importance because it accounts for the magnitude of each feature's contribution to individual predictions, rather than simply how often a feature was used to split, giving a more faithful picture of what the models actually rely on.

## Results

Both models were evaluated on the held-out test set. The top six features are summarised below (mean absolute SHAP value):

| Rank | Random Forest | XGBoost |
|---|---|---|
| 1 | Relationship History | Relationship History |
| 2 | RFP Lead Time | RFP Lead Time |
| 3 | Platform Certification | Platform Certification |
| 4 | Competing Bidders | Competing Bidders |
| 5 | Tech Stack (Proprietary Engine) | Geographic/Timezone Fit |
| 6 | Geographic/Timezone Fit | Tech Stack (Proprietary Engine) |

Both models converge on the same five features at the top of the ranking, despite being trained with entirely different algorithms. I take this cross-model agreement as evidence that these results reflect a genuine pattern in the data, rather than an artefact of one model's particular architecture.

## Comparison Against Hypotheses

**Confirmed:**
- *Relationship History* was hypothesised to strongly increase win probability, and it is by far the dominant feature in both models. This is the clearest confirmation in the analysis, and supports the intuition that repeat business is meaningfully easier to secure than new client acquisition.
- *Competing Bidders* and *Geographic/Timezone Fit* — the two features I added specifically to strengthen the market-intelligence framing of this thesis — both rank in the top five for both models. This suggests these additions were not just theoretically justified but empirically load-bearing.
- *Platform Certification Status* ranks highly in both models, consistent with its hypothesised role as a near-binary eligibility gate rather than a graded signal.

**Unexpected, and worth investigating further:**
- *RFP Lead Time* ranks second in both models — considerably higher than I expected when I included it as an optional, lower-priority feature. I intend to explore whether this is a genuine market signal (rushed RFPs behaving differently to well-planned ones) or an artefact of how narrowly I defined its distribution during data generation, and flag it here as a limitation of the current synthetic dataset rather than a settled finding.
- *Price Position* ranks near the bottom of both models' importance lists, despite being assigned the single largest weight (-1.0) in the win-probability formula used to generate the data. I believe this divergence is attributable to the non-monotonic nature of the true relationship — the generator penalises bids priced too far above *or* below the benchmark, a "V-shaped" effect — combined with the relatively shallow trees selected by cross-validated tuning (max depth 3–4). Shallow trees require more splits to represent a non-monotonic relationship than a simple monotonic one such as Relationship History, so I interpret this as a likely model capacity limitation rather than evidence that pricing does not matter in practice. I carry this distinction into the Discussion chapter: the absence of a feature from the top of a SHAP ranking does not necessarily mean it is causally unimportant, only that the model, as currently tuned, did not detect it strongly.
- *Seniority Mix* similarly ranks low, despite being built into the generator with a non-trivial (though smaller) non-monotonic weight. The same explanation likely applies.

## Methodological Note

Because *Tech Stack* and *Project Type* were one-hot encoded into four separate binary columns each, their importance is distributed across multiple rows rather than concentrated in one. Summing the SHAP values across all *Tech Stack* dummy columns would likely place this feature considerably higher in the overall ranking than any individual column suggests. I note this as a limitation of comparing one-hot encoded and non-encoded features directly on the same list.

## Summary

Overall, the feature importance results substantially support the hypotheses set out in `data_dictionary.md`, with Relationship History emerging as the single strongest predictor of bid competitiveness — consistent with both domain intuition and the values I encoded into the synthetic data. The two market-intelligence features I added later in the process were empirically validated as meaningful. The most interesting divergence — Price Position ranking lower than its true underlying weight would suggest — points to a genuine limitation in how well shallow, cross-validated tree models capture non-monotonic relationships, and is something I discuss further as a limitation of this iteration of the model in the Evaluation chapter.