import random
import pandas as pd
import math

teams = ["CSK","MI","RCB","KKR","RR","SRH","DC","PBKS","GT","LSG"]
venues = [
    "M Chinnaswamy Stadium",
    "Wankhede Stadium",
    "MA Chidambaram Stadium",
    "Eden Gardens",
    "Arun Jaitley Stadium",
    "Narendra Modi Stadium",
    "Sawai Mansingh Stadium"
]

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

rows = []

for _ in range(700):
    batting = random.choice(teams)
    bowling = random.choice([t for t in teams if t != batting])
    venue = random.choice(venues)

    overs = round(random.uniform(5, 19.5), 1)
    balls_left = max(6, int(120 - overs * 6))

    score = random.randint(40, 180)
    target = score + random.randint(5, 80)

    runs_left = target - score
    wickets_left = random.randint(2, 9)

    current_rr = round(score / overs, 2)
    required_rr = round((runs_left * 6) / balls_left, 2)

    rr_diff = current_rr - required_rr
    wicket_factor = wickets_left / 10

    raw_score = (rr_diff * 0.9) + (wicket_factor * 1.3)
    win_prob = sigmoid(raw_score)

    result = 1 if random.random() < win_prob else 0

    rows.append([
        batting, bowling, venue,
        runs_left, balls_left, wickets_left,
        current_rr, required_rr, result
    ])

df = pd.DataFrame(rows, columns=[
    "batting_team","bowling_team","venue",
    "runs_left","balls_left","wickets_left",
    "current_rr","required_rr","result"
])

df.to_csv("data/matches.csv", index=False)
print("✅ matches.csv generated with", len(df), "rows")
