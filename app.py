from flask import Flask, request
from scipy.sparse import hstack
import pandas as pd
import os

from model_utils import load_model

# =====================================================
# OPTIONAL GEMINI CONFIG (SAFE)
# =====================================================
USE_GEMINI = False  # set True only if you configure API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if USE_GEMINI and GEMINI_API_KEY:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-pro")

# =====================================================
# LOAD TRAINED MODELS
# =====================================================
category_model = load_model("category_model")
priority_model = load_model("priority_model")
risk_model = load_model("risk_model")

tfidf = load_model("tfidf_vectorizer")
category_encoder = load_model("category_encoder")
priority_encoder = load_model("priority_encoder")

# =====================================================
# LOAD COMPANY EMPLOYEE DATA
# =====================================================
employees_df = pd.read_csv("data/employees.csv")

# Normalize values (prevents sorting bugs)
employees_df["availability_score"] = employees_df["availability"].map(
    {"Low": 1, "Medium": 2, "High": 3}
)

employees_df["experience_score"] = employees_df["experience"].map(
    {"Junior": 1, "Mid": 2, "Senior": 3}
)

# =====================================================
# TEAM-BASED ASSIGNMENT LOGIC (FIXED)
# =====================================================
def assign_team(category, team_size):
    """
    1. Choose best team based on skill density
    2. Select top N members from that team
    """

    # Teams that can support required size
    team_counts = employees_df["team"].value_counts()
    eligible_teams = team_counts[team_counts >= team_size].index.tolist()

    if not eligible_teams:
        return None, []

    best_team = None
    best_team_score = -1

    # -------- Select best team --------
    for team in eligible_teams:
        team_members = employees_df[employees_df["team"] == team]
        score = 0

        for _, emp in team_members.iterrows():
            skills = emp["skills"].split("|")
            if category in skills:
                score += 2
            score += emp["availability_score"] * 0.5
            score += emp["experience_score"] * 0.5

        if score > best_team_score:
            best_team_score = score
            best_team = team

    # -------- Pick best N members --------
    selected_members = (
        employees_df[employees_df["team"] == best_team]
        .sort_values(
            by=["availability_score", "experience_score"],
            ascending=False
        )
        .head(team_size)
    )

    return best_team, selected_members["name"].tolist()

# =====================================================
# OPTIONAL GEMINI EXPLANATION
# =====================================================
def explain_assignment(category, team, members):
    if not (USE_GEMINI and GEMINI_API_KEY):
        return None

    prompt = f"""
    Explain briefly why the following team was selected.

    Task Category: {category}
    Team: {team}
    Members: {', '.join(members)}
    """

    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception:
        return None

# =====================================================
# FLASK APP
# =====================================================
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        task_text = request.form["task"]
        workload = int(request.form["workload"])
        days_left = int(request.form["days_left"])
        team_size = int(request.form["team_size"])

        # -------- Urgency (simple + stable) --------
        urgency = 0.9 if any(
            w in task_text.lower()
            for w in ["critical", "urgent", "blocking", "failure"]
        ) else 0.5

        # -------- CATEGORY --------
        text_vec = tfidf.transform([task_text])
        cat_enc = category_model.predict(text_vec)[0]
        category = category_encoder.inverse_transform([cat_enc])[0]

        # -------- PRIORITY --------
        pr_vec = hstack([text_vec, [[workload, urgency]]])
        pr_enc = priority_model.predict(pr_vec)[0]
        priority = priority_encoder.inverse_transform([pr_enc])[0]

        # -------- RISK --------
        risk = risk_model.predict_proba(
            [[workload, days_left, pr_enc]]
        )[0][1]

        # -------- TEAM ASSIGNMENT --------
        assigned_team, members = assign_team(category, team_size)

        if not members:
            result = "<b>No team available for the requested size.</b>"
        else:
            members_html = "<br>".join(members)

            explanation = explain_assignment(category, assigned_team, members)
            explanation_html = f"<br><br><b>AI Explanation:</b><br>{explanation}" if explanation else ""

            result = f"""
            <h3>Result</h3>
            Category: <b>{category}</b><br>
            Priority: <b>{priority}</b><br>
            Risk of Delay: <b>{round(risk, 2)}</b><br><br>

            Assigned Team: <b>{assigned_team}</b><br>
            Team Members:<br>
            {members_html}
            {explanation_html}
            """

    return f"""
    <h2>AI Task Management System</h2>

    <form method="post">
        Task Description:<br>
        <input type="text" name="task" size="80"><br><br>

        Current User Workload:<br>
        <input type="number" name="workload" value="8"><br><br>

        Days Left to Deadline:<br>
        <input type="number" name="days_left" value="5"><br><br>

        Required Team Size:<br>
        <input type="number" name="team_size" value="3"><br><br>

        <button type="submit">Assign Task</button>
    </form>

    <br>{result}
    """

# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
