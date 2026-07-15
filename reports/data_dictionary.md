# To address RQ1, I formulated a set of domain-driven hypotheses about which proposal features are most likely to influence bid success. These hypotheses are summarised in Table X below. They represent the Engineering BU's implicit assumptions about what drives competitiveness. In Phase 5, I will compare these hypotheses against the actual feature importance derived from the trained model (using SHAP values). Any alignment or divergence will be discussed as part of the evaluation.
Final Feature List
Target Field	Definition
Win Outcome	Binary — Won / Lost. Resolved bids only; Pending bids are scored later, not trained on.
Model Inputs

Feature	Type	Definition
Client Segment	Categorical	AAA Publisher, Platform Holder, Indie Studio, or Mobile F2P.
Tech Stack	Categorical	Unreal Engine, Unity, Proprietary Engine, or Cross-platform SDK.
Project Type	Categorical	Full Co-Dev, Port/Remaster, Live-Ops Support, or QA+Engineering.
Effort	Numeric (derived)	Team Size × Duration (person-months) — replaces raw Team Size/Duration as a model input.
Price Position	Numeric (derived)	(Bid Value ÷ Effort) vs. benchmark rate for similar Client Segment/Tech Stack, as % deviation — replaces raw Bid Value as a model input.
Relationship History	Ordinal categorical	New / Warm / Strategic.
Seniority Mix	Numeric	Proportion of proposed staff who are senior-level (0–1).
Portfolio Similarity	Numeric	Similarity score (0–1) to Virtuos' past successful projects (genre/platform/scope overlap).
Competing Bidders	Numeric	Count of other studios bidding on the same RFP.
Geographic/Timezone Fit	Numeric/ordinal	Working-hours overlap between proposed Virtuos site(s) and client's location.
Platform Certification Status	Boolean/categorical	Whether Virtuos holds active first-party certification for the target platform, where applicable.
RFP Lead Time	Numeric	Days between RFP release and bid submission deadline.
Display-Only Fields

Field	Definition
Team Size	Raw proposed headcount — dashboard display; superseded by Effort for modeling.
Duration	Raw proposed project length in months — dashboard display; superseded by Effort.
Bid Value	Raw proposed contract value — dashboard display; superseded by Price Position.