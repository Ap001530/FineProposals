What decision does the dashboard support?
Something like: "Should Engineering bid on this proposal, and at what price, to maximize win probability without eroding margin?" 
What exactly is the model predicting?
My recommendation: binary classification, Won vs. Lost, trained only on resolved bids. "Pending" bids are never used for training; they're what you run the finished model against later. This avoids the mess of a three-class model where "Pending" isn't really an outcome, it's a missing label.
What counts as model success (RQ2)?
A concrete, checkable threshold, e.g.: "F1 ≥ 0.75 on held-out synthetic test data, prioritizing recall on the 'Lost' class so the tool doesn't systematically overstate confidence.", pick a number you can actually defend later, not just "high accuracy."
What counts as artifact success (RQ3)?
This one's qualitative, e.g.: "A BU stakeholder can identify the top 3 drivers behind a prediction and test one what-if scenario in under 30 seconds."

