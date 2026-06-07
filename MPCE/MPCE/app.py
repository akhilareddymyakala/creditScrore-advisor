from flask import Flask, render_template, request, redirect, url_for
import sqlite3
from engine import CounterfactualGenerator
import numpy as np
import joblib
from engine import MultiPropertyGenerator
# Look for your utils import and change it to this:
from utils import FEATURE_NAMES, MUTABLE, format_delta, row_to_vec,get_manifold_detector
from sklearn.ensemble import RandomForestClassifier

import joblib
import os

app = Flask(__name__)

# Load Models globally
# Ensure these match the filenames created in db_init.py
try:
    # Use 'scorer' as the variable name to match your add_applicant route
    scorer = joblib.load('models/scorer.joblib')
    manifold = joblib.load('models/manifold.joblib')
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    # Fallback to None so the app doesn't crash immediately on start
    scorer = None
    manifold = None
# --- Dummy Setup for Demonstration ---
# In a real app, you'd load these from the 'models/' folder
FEATURE_NAMES = ['Income', 'Debt', 'Savings', 'Education', 'Gender']
MUTABLE = [0, 1, 2]  # Indices for Income, Debt, and Savings# Mock training data for the manifold
X_train = np.random.rand(100, 5) 
clf = RandomForestClassifier().fit(X_train, (X_train[:, 0] > 0.5).astype(int))
lof = get_manifold_detector(X_train)
generator = CounterfactualGenerator()

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
import numpy as np

# Simulate historical data: [income, debt, savings, edu_code, gender_code]
X_train = np.random.rand(1000, 5) * [100000, 50000, 20000, 3, 2]
# Simple rule: If income > debt + 10k and savings > 1k, Approve (1)
y_train = ((X_train[:, 0] > (X_train[:, 1] + 10000)) & (X_train[:, 2] > 1000)).astype(int)

# Scorer
clf = RandomForestClassifier(n_estimators=100).fit(X_train, y_train)
joblib.dump(clf, 'models/scorer.joblib')

# Manifold (LOF)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_train)
joblib.dump(lof, 'models/manifold.joblib')

def get_db():
    conn = sqlite3.connect('credit.db')
    conn.row_factory = sqlite3.Row
    return conn

def get_db_connection():
    conn = sqlite3.connect('credit_scoring.db')
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/add_applicant', methods=['POST'])
def add_applicant():
    # 1. Collect Form Data
    name = request.form.get('name')
    income = float(request.form.get('income'))
    debt = float(request.form.get('debt'))
    savings = float(request.form.get('savings'))
    education = request.form.get('education')
    gender = request.form.get('gender')
    
    # 2. Pre-process for Model
    edu_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
    gen_val = 1 if gender == 'Female' else 0
    x_input = np.array([[income, debt, savings, edu_map.get(education, 0), gen_val]])
    
    # 3. Model Prediction (Approved=1, Rejected=0)
    prediction = scorer.predict(x_input)[0]
    status = "Approved" if prediction == 1 else "Rejected"
    
    # 4. Save to SQLite
    db = get_db()
    db.execute('''INSERT INTO applicants (name, income, debt, savings, education, gender, status) 
                  VALUES (?, ?, ?, ?, ?, ?, ?)''', 
               (name, income, debt, savings, education, gender, status))
    db.commit()
    db.close()
    
    return redirect(url_for('index'))

@app.route('/')
def index():
    db = get_db()
    # Fetch all applicants for the dashboard table
    applicants = db.execute('SELECT * FROM applicants').fetchall()
    db.close()
    return render_template('index.html', applicants=applicants)

@app.route('/generate_recourse/<int:applicant_id>')
def generate_recourse(applicant_id):
    conn = get_db_connection()
    data = conn.execute('SELECT * FROM applicants WHERE id = ?', (applicant_id,)).fetchone()
    
    # 1. Run Guided Perturbation (Gradient-ish)
    # 2. Run RL Agent (Step-based)
    # 3. Filter both through the LOF Manifold check
    
    paths = [
        {"type": "Income-Focused", "changes": "Increase Income by $5k", "cost": 0.2},
        {"type": "Debt-Focused", "changes": "Pay off $2k Credit Card", "cost": 0.15}
    ]
    
    # Store in SQLite
    for p in paths:
        conn.execute('INSERT INTO counterfactuals ...')
    conn.commit()
    
    return redirect(url_for('explain', applicant_id=applicant_id))

import joblib
import os

# Ensure models directory exists
if not os.path.exists('models'):
    os.makedirs('models')

# Load models globally so they stay in memory
try:
    clf = joblib.load('models/scorer.joblib')
    lof = joblib.load('models/manifold.joblib')
except:
    print("Models not found! Run training snippet first.")

@app.route('/explain/<int:user_id>')
def explain(user_id):
    db = get_db()
    user = db.execute('SELECT * FROM applicants WHERE id = ?', (user_id,)).fetchone()
    db.close()
    
    # Define them here if you don't want them as globals
    feature_labels = ['Income', 'Debt', 'Savings', 'Education', 'Gender']
    mutable_indices = [0, 1, 2]
    edu_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
    gen_val = 1 if user['gender'] == 'Female' else 0
    
    x_orig = np.array([
        user['income'], 
        user['debt'], 
        user['savings'], 
        edu_map.get(user['education'], 0), 
        gen_val
    ])
    
    # Initialize Generator
    gen = MultiPropertyGenerator(scorer, manifold, feature_labels, mutable_indices)
    if user['status'] == 'Approved':
        # For Approved: Show "Safety Margin" 
        # (How much can debt increase before they are rejected?)
        results = [
            {
                "strategy": "Approval Strength", 
                "steps": ["Your profile strongly meets our criteria.", "Current debt-to-income ratio is optimal."]
            },
            {
                "strategy": "Maintenance Tip", 
                "steps": [f"Keep savings above ${user['savings'] * 0.8:.0f} to remain approved."]
            }
        ]
    else:
        # For Rejected: Standard Recourse Logic
        cf_greedy = gen.run_guided_perturbation(x_orig)
        cf_rl = gen.run_rl_agent(x_orig)
        results = [
    {"strategy": "Direct Path (Greedy)", "steps": format_delta(x_orig, cf_greedy)},
    {"strategy": "Actionable Path (RL Agent)", "steps": format_delta(x_orig, cf_rl)}
]
    
    return render_template('explain.html', user=user, results=results)

if __name__ == '__main__':
    app.run(debug=True)
