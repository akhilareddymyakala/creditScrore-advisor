CREATE TABLE applicants (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    income REAL,
    savings REAL,
    debt REAL,
    education_level TEXT, -- Immutable
    gender TEXT,          -- Immutable
    status TEXT DEFAULT 'Rejected'
);

CREATE TABLE counterfactuals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    applicant_id INTEGER,
    path_type TEXT, -- e.g., "Path A: Income Boost"
    suggested_changes TEXT,
    cost_score REAL,
    FOREIGN KEY (applicant_id) REFERENCES applicants(id)
);