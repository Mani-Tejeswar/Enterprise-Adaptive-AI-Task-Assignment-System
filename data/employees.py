import pandas as pd
import random

teams = {
    "Backend": ["Bug", "Feature", "Performance", "Security"],
    "Frontend": ["Design", "UI/UX Design", "Accessibility"],
    "DevOps": ["DevOps", "Monitoring", "Cloud"],
    "QA": ["Testing", "Automation"],
    "Data": ["Data Analysis", "Research", "ML"],
    "Docs": ["Documentation", "Compliance"]
}

experience_levels = ["Junior", "Mid", "Senior"]
availability_levels = ["Low", "Medium", "High"]

employees = []

emp_id = 1
for team, skills in teams.items():
    for _ in range(8 if emp_id <= 48 else 50 - emp_id + 1):
        employees.append([
            f"E{emp_id:03d}",
            f"Employee_{emp_id}",
            team,
            "|".join(skills),
            random.choice(experience_levels),
            random.choice(availability_levels)
        ])
        emp_id += 1
        if emp_id > 50:
            break

df = pd.DataFrame(
    employees,
    columns=["employee_id", "name", "team", "skills", "experience", "availability"]
)

df.to_csv("data/employees.csv", index=False)
print("✅ 50 employees generated with teams")
