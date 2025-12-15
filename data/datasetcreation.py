import random
import pandas as pd
from datetime import datetime, timedelta
import uuid

# -------------------------------
# CONFIG
# -------------------------------
NUM_ROWS = 3000

projects = ["Eagle", "Viper", "Phoenix", "Omega", "Atlas"]
users = [f"user_{i}" for i in range(1, 26)]
creators = ["alice", "bob", "charlie", "david", "emma"]

categories = ["Bug", "Feature", "Design", "Testing", "Documentation", "DevOps", "Research"]
priorities = ["Low", "Medium", "High"]
statuses = ["New", "In Progress", "Completed"]

task_templates = {
    "Bug": [
        "Fix critical payment failure affecting checkout flow",
        "Resolve authentication bug causing login failures",
        "Debug API timeout issue under high load",
        "Fix UI crash occurring on mobile devices"
    ],
    "Feature": [
        "Implement user profile management feature",
        "Add advanced search filtering functionality",
        "Develop role-based access control system",
        "Build real-time notification service"
    ],
    "Design": [
        "Design UI/UX mockups for admin dashboard",
        "Create branding assets for mobile application",
        "Redesign onboarding experience for new users"
    ],
    "Testing": [
        "Create end-to-end test cases for payment module",
        "Perform regression testing before production release",
        "Automate unit tests for backend services"
    ],
    "Documentation": [
        "Write API documentation for public endpoints",
        "Update system architecture documentation",
        "Prepare deployment and setup guides"
    ],
    "DevOps": [
        "Set up CI/CD pipeline for staging environment",
        "Migrate infrastructure to cloud platform",
        "Configure monitoring and alerting system"
    ],
    "Research": [
        "Analyze user behavior data for insights",
        "Research scalability improvements for backend",
        "Evaluate new authentication frameworks"
    ]
}

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------

def generate_dates():
    created = datetime.now() - timedelta(days=random.randint(1, 60))
    due = created + timedelta(days=random.randint(3, 20))
    return created.date(), due.date()

def assign_priority(category, workload, description):
    desc = description.lower()
    if "critical" in desc or "failure" in desc or workload > 12:
        return "High"
    if category in ["Bug", "DevOps"]:
        return random.choices(["Medium", "High"], weights=[2, 3])[0]
    if category in ["Documentation", "Design"]:
        return random.choices(["Low", "Medium"], weights=[3, 2])[0]
    return random.choice(priorities)

def urgency_score(priority, workload):
    base = {"Low": 0.3, "Medium": 0.6, "High": 0.9}[priority]
    return min(1.0, base + workload * 0.02)

def risk_probability(priority, workload, days_left):
    risk = 0.2
    if priority == "High":
        risk += 0.3
    if workload > 10:
        risk += 0.2
    if days_left < 5:
        risk += 0.2
    return round(min(1.0, risk), 2)

# -------------------------------
# DATA GENERATION
# -------------------------------

data = []

for _ in range(NUM_ROWS):
    category = random.choice(categories)
    description = random.choice(task_templates[category])
    project = random.choice(projects)
    assigned_user = random.choice(users)
    created_by = random.choice(creators)

    created_date, due_date = generate_dates()
    days_to_deadline = (due_date - created_date).days

    workload = random.randint(1, 15)
    priority = assign_priority(category, workload, description)

    urgency = round(urgency_score(priority, workload), 2)
    estimated_effort = random.randint(3, 16)
    skill_match = round(random.uniform(0.6, 0.95), 2)

    risk = risk_probability(priority, workload, days_to_deadline)

    status = random.choices(
        statuses, weights=[3, 4, 3]
    )[0]

    missed_deadline = 1 if risk > 0.65 and status != "Completed" else 0

    explanation_priority = f"Priority set to {priority} due to urgency keywords and workload level"
    explanation_assignment = f"{assigned_user} selected based on workload balance and skill match"

    data.append([
        f"TSK-{uuid.uuid4().hex[:8].upper()}",
        project,
        f"{description} for project '{project}'.",
        created_by,
        created_date,
        category,
        priority,
        urgency,
        estimated_effort,
        due_date,
        days_to_deadline,
        assigned_user,
        skill_match,
        workload,
        risk,
        missed_deadline,
        status,
        explanation_priority,
        explanation_assignment
    ])

columns = [
    "task_id",
    "project_name",
    "task_description",
    "created_by",
    "created_date",
    "category",
    "priority",
    "urgency_score",
    "estimated_effort",
    "due_date",
    "days_to_deadline",
    "assigned_user",
    "user_skill_match",
    "user_workload",
    "risk_of_delay",
    "missed_deadline",
    "status",
    "explanation_priority",
    "explanation_assignment"
]

df = pd.DataFrame(data, columns=columns)

# -------------------------------
# SAVE DATASET
# -------------------------------
df.to_csv("ai_task_management_dataset_3000.csv", index=False)

print("✅ Dataset generated successfully!")
print("Rows:", len(df))
print("Saved as: ai_task_management_dataset_3000.csv")
