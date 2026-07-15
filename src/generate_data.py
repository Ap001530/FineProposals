import numpy as np
import pandas as pd

n = 3000
client_segment = np.random.choice(
    ["AAA Publisher", "Platform Holder", "Indie Studio", "Mobile F2P"],
    size=n,
    p=[0.30, 0.15, 0.35, 0.20]
)

print(client_segment)
tech_stack = np.random.choice(
    ["Unreal Engine", "Unity", "Proprietary Engine", "Cross-platform SDK"],
    size=n,
    p=[0.35, 0.30, 0.20, 0.15]
)

project_type = np.random.choice(
    ["Full Co-Dev", "Port/Remaster", "Live-Ops Support", "QA+Engineering"],
    size=n,
    p=[0.30, 0.25, 0.25, 0.20]
)

relationship_history = np.random.choice(
    ["New", "Warm", "Strategic"],
    size=n,
    p=[0.40, 0.35, 0.25]
)

print(tech_stack)
print(project_type)
print(relationship_history)

team_size = np.random.lognormal(mean=2.5, sigma=0.4, size=n)
duration = np.random.gamma(shape=4, scale=2.3, size=n)

print(team_size)
print(duration)
effort = team_size * duration

benchmark_rate = 10000  # dollars per person-month, a rough baseline
bid_value = effort * benchmark_rate * np.random.normal(loc=1.0, scale=0.15, size=n)

price_position = (bid_value / effort - benchmark_rate) / benchmark_rate

print(effort)
print(bid_value)
print(price_position)

seniority_mix = np.random.beta(a=2, b=3, size=n)
portfolio_similarity = np.random.beta(a=2, b=2, size=n)
competing_bidders = np.random.poisson(lam=3, size=n)
geo_fit = np.random.beta(a=2, b=2, size=n)
platform_cert = np.random.binomial(n=1, p=0.6, size=n)
rfp_lead_time = np.random.exponential(scale=21, size=n)

print(seniority_mix)
print(portfolio_similarity)
print(competing_bidders)
print(geo_fit)
print(platform_cert)
print(rfp_lead_time)

relationship_score = np.select(
    [relationship_history == "New", relationship_history == "Warm", relationship_history == "Strategic"],
    [0.0, 0.5, 1.0]
)

tech_match_bonus = np.where(np.isin(tech_stack, ["Unreal Engine", "Unity"]), 1.0, 0.5)

short_lead_penalty = np.where(rfp_lead_time < 10, 1.0, 0.0)

noise = np.random.normal(loc=0, scale=0.5, size=n)

logit = (
    -1.15
    + 0.9 * relationship_score
    - 0.6 * np.abs(price_position)
    + 0.7 * tech_match_bonus
    + 0.5 * portfolio_similarity
    - 0.4 * np.abs(seniority_mix - 0.4)
    - 0.5 * (competing_bidders / 5)
    + 0.5 * geo_fit
    + 0.4 * platform_cert
    - 0.3 * short_lead_penalty
    + noise
)

win_probability = 1 / (1 + np.exp(-logit))
won = np.random.binomial(1, win_probability)

print(win_probability)
print(won)
print("Win rate:", won.mean())

df = pd.DataFrame({
    "client_segment": client_segment,
    "tech_stack": tech_stack,
    "project_type": project_type,
    "relationship_history": relationship_history,
    "team_size": team_size,
    "duration": duration,
    "effort": effort,
    "bid_value": bid_value,
    "price_position": price_position,
    "seniority_mix": seniority_mix,
    "portfolio_similarity": portfolio_similarity,
    "competing_bidders": competing_bidders,
    "geo_fit": geo_fit,
    "platform_cert": platform_cert,
    "rfp_lead_time": rfp_lead_time,
    "won": won,
})

df.to_csv("data/raw/synthetic_bids.csv", index=False)
print(f"Saved {len(df)} rows. Win rate: {won.mean():.2f}")