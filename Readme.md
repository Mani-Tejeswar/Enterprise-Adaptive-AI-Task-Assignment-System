🚀 Enterprise-Adaptive AI Task Assignment System
📌 Overview

The Enterprise-Adaptive AI Task Assignment System is an intelligent system that analyzes task descriptions using NLP and Machine Learning, predicts task category, priority, and risk of delay, and dynamically assigns an appropriate team and team members based on company-provided employee data.

The system is company-agnostic and adapts to different organizations without code changes by consuming external employee datasets.

🎯 Key Capabilities

Natural language task analysis

Task category classification

Task priority prediction

Deadline risk estimation

Team-based task assignment

Skill, availability, and experience-aware allocation

Simple browser-based interface

🏗️ High-Level Architecture
Task Input (Text)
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
Enterprise-Adaptive-AI-Task-Assignment-System/
│
├── data/
│   ├── ai_task_management_dataset_3000.csv
│   └── employees.csv
│
├── saved_models/
│
├── eda.py
├── train_models.py
├── model_utils.py
├── generate_employees.py
├── app.py
└── README.md

📊 Datasets
🔹 Task Dataset (Training Only)

Used exclusively for training ML models.

Key fields:

task_description

category

priority

user_workload

days_to_deadline

missed_deadline

🔹 Employee Dataset (Company Input)

Provided by the organization at runtime.

Key fields:

employee_id

name

team

skills

experience

availability

🤖 Machine Learning Components
Component	Description
Category Prediction	TF-IDF + ML classifier
Priority Prediction	Text + workload features
Risk Prediction	Supervised classification model

Multiple models are trained and compared, with the best-performing model selected.

👥 Team-Based Assignment Logic

Selects teams that satisfy the required team size

Scores teams based on skill relevance, availability, and experience

Assigns the top N team members from the selected team

This approach mirrors real-world task allocation in engineering teams.

🖥️ User Interface

A simple web interface allows users to:

Enter task description

Specify workload and deadline

Define required team size

View predictions and assigned team members

No API or REST knowledge is required.

🧠 LLM Usage (Optional)

An LLM (Gemini) is optionally used to generate a short explanation of the team assignment; if unavailable, the system automatically falls back to manual rule-based logic.

🚀 How to Run
pip install -r requirements.txt
python generate_employees.py
python train_models.py
python app.py


Open in browser:

http://127.0.0.1:5000/

📌 Example Output
Category: Bug
Priority: High
Risk of Delay: 0.68

Assigned Team: Backend
Team Members:
Employee_4
Employee_9
Employee_12

🧪 Technologies Used

Python

Pandas, NumPy

Scikit-learn

XGBoost

Flask

NLP (TF-IDF)

Gemini API (optional)

🏁 Conclusion

This project demonstrates how AI-driven task analysis combined with company-aware team allocation can support scalable, realistic task assignment in enterprise environments.
