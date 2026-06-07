import sqlite3
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
import os

def init_system():
    # 1. Database Setup
    conn = sqlite3.connect('credit.db')
    cursor = conn.cursor()
    cursor.execute('DROP TABLE IF EXISTS applicants')
    cursor.execute('''
        CREATE TABLE applicants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, income REAL, debt REAL, savings REAL, 
            education TEXT, gender TEXT, status TEXT
        )
    ''')
    
    sample_data = [
        ('Alice Smith', 45000, 15000, 2000, 'Bachelor', 'Female', 'Rejected'),
        ('Bob Johnson', 30000, 25000, 500, 'High School', 'Male', 'Rejected'),
        ('Charlie Brown', 55000, 40000, 1200, 'Master', 'Non-binary', 'Rejected')
    ]
    cursor.executemany('INSERT INTO applicants (name, income, debt, savings, education, gender, status) VALUES (?,?,?,?,?,?,?)', sample_data)
    conn.commit()
    conn.close()

    # 2. Model Training (Simulated Historical Data)
    if not os.path.exists('models'): os.makedirs('models')
    
    # [Income, Debt, Savings, Edu_Code, Gender_Code]
    X_train = np.random.rand(1000, 5) * [100000, 50000, 20000, 3, 1]
    y_train = ((X_train[:, 0] > (X_train[:, 1] + 10000)) & (X_train[:, 2] > 1000)).astype(int)

    # Scorer (The Model we want to explain)
    clf = RandomForestClassifier(n_estimators=50).fit(X_train, y_train)
    joblib.dump(clf, 'models/scorer.joblib')

    # Manifold (The "Realistic" Guard)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_train)
    joblib.dump(lof, 'models/manifold.joblib')
    print("System Initialized: Database created and models trained.")

if __name__ == "__main__":
    init_system()