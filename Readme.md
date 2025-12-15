🧠 AI Task Management System (Team-Aware & Company-Adaptive)
📌 Overview

The AI Task Management System is an end-to-end intelligent system that analyzes task descriptions using NLP and Machine Learning, predicts task category, priority, and risk of delay, and assigns an appropriate team and team members based on company-provided employee data.

The system is company-agnostic: it adapts dynamically to any organization by consuming its employee dataset (teams, skills, experience, availability) without hard-coding users.

🎯 Key Features

Natural language task analysis (NLP + ML)

Task category classification

Task priority prediction

Deadline risk prediction

Team-based task assignment

Skill, availability, and experience-aware assignment

Optional LLM (Gemini) explanations

Simple web interface (no API knowledge required)

🏗️ System Architecture
User Task Input
      ↓
NLP + ML Models
(Category • Priority • Risk)
      ↓
Company Employee Data
(Teams • Skills • Availability)
      ↓
Team Selection
      ↓
Team Member Assignment

📁 Project Structure
AI-Powered-Task-Management-System/
│
├── data/
│   ├── ai_task_management_dataset_3000.csv   # Training dataset
│   └── employees.csv                         # Company employee data
│
├── saved_models/                             # Trained models
│
├── eda.py                                   # Exploratory Data Analysis
├── train_models.py                          # Model training & selection
├── model_utils.py                           # Save/load models
├── app.py                                   # Web app + assignment logic
├── generate_employees.py                    # Employee data generator
└── README.md

📊 Dataset Description
Task Dataset (ai_task_management_dataset_3000.csv)

Used only for training ML models.

Key columns:

task_description

category

priority

user_workload

days_to_deadline

missed_deadline

urgency_score

Employee Dataset (employees.csv)

Provided by the company at runtime.

Key columns:

employee_id

name

team

skills

experience

availability

🤖 Machine Learning Models
Problem	Model Type
Task Category	TF-IDF + RandomForest / XGBoost
Task Priority	Text + workload features
Deadline Risk	RandomForest / XGBoost (ROC-AUC based selection)

Multiple models are trained and compared; the best performing model is selected automatically.

👥 Team-Based Assignment Logic

Task assignment is rule-based and explainable, not ML-based:

Identify teams that can satisfy the requested team size

Score teams based on:

Skill density for task category

Availability

Experience level

Select the best team

Assign top N team members

This mirrors how real project managers allocate work.

🖥️ Web Interface

The system includes a simple browser-based UI:

Inputs:

Task description

Current workload

Days left to deadline

Required team size

Outputs:

Predicted category

Predicted priority

Risk of delay

Assigned team

Assigned team members

No REST or API knowledge is required to use the system.

🧠 Optional LLM Integration (Gemini)

Gemini can be enabled to explain why a team was selected

Completely optional

Safe fallback if API key is not provided

USE_GEMINI = True

🚀 How to Run
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Generate employee data
python generate_employees.py

3️⃣ Train models
python train_models.py

4️⃣ Run application
python app.py

5️⃣ Open browser
http://127.0.0.1:5000/

💬 Example Output
Category: Bug
Priority: High
Risk of Delay: 0.72

Assigned Team: Backend
Team Members:
Employee_3
Employee_7
Employee_12

🧪 Technologies Used

Python

Pandas, NumPy

Scikit-learn

XGBoost

Flask

TF-IDF (NLP)

Gemini API (optional)

🧠 Design Decisions

Training data and employee data are strictly separated

Assignment logic is data-driven, not hard-coded

Models are modular and replaceable

System is designed to scale across companies

📌 Future Improvements

Skill embeddings for semantic matching

Team workload tracking over time

Role-based access control

Dashboard visualization

Real-time updates

🏁 Conclusion

This project demonstrates how AI, ML, and simple decision logic can be combined to build a realistic, enterprise-ready task management system that adapts to different organizations without code changes.