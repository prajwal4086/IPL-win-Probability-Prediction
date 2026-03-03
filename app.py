from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)
model = pickle.load(open("model/win_model.pkl", "rb"))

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

@app.route("/")
def home():
    return render_template("index.html", teams=teams, venues=venues)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        batting = request.form["batting"]
        bowling = request.form["bowling"]
        venue   = request.form["venue"]

        score   = int(float(request.form["score"]))
        wickets = int(float(request.form["wickets"]))
        overs   = float(request.form["overs"])
        target  = int(float(request.form["target"]))

        if overs <= 0 or overs > 20:
            raise ValueError("Overs must be between 0.1 and 20")
        if wickets < 0 or wickets > 9:
            raise ValueError("Wickets must be between 0 and 9")
        if target <= score:
            raise ValueError("Target must be greater than score")

        runs_left = target - score
        balls_left = max(6, 120 - int(round(overs * 6)))
        wickets_left = 10 - wickets

        current_rr = round(score / overs, 2)
        required_rr = round((runs_left * 6) / balls_left, 2)

        X = pd.DataFrame([{
            "batting_team": batting,
            "bowling_team": bowling,
            "venue": venue,
            "runs_left": runs_left,
            "balls_left": balls_left,
            "wickets_left": wickets_left,
            "current_rr": current_rr,
            "required_rr": required_rr
        }])

        prob = model.predict_proba(X)[0]

        batting_win = round(prob[1] * 100, 2)
        bowling_win = round(prob[0] * 100, 2)

        return render_template(
            "index.html",
            teams=teams, venues=venues,
            result=True,
            batting=batting,
            bowling=bowling,
            batting_win=batting_win,
            bowling_win=bowling_win,
            target=target, score=score,
            wickets=wickets, overs=overs
        )

    except Exception as e:
        return render_template(
            "index.html",
            teams=teams, venues=venues,
            error=str(e)
        )

if __name__ == "__main__":
    app.run(debug=True)
