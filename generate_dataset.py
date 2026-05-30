"""
DecodeLabs | Data Analytics Internship — Project 2
HR Employee Dataset Generator
Generates a realistic synthetic HR dataset for EDA
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 500

departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations', 'Product']
dept_weights = [0.25, 0.20, 0.12, 0.08, 0.10, 0.15, 0.10]

job_levels = ['Junior', 'Mid', 'Senior', 'Lead', 'Manager', 'Director']
level_weights = [0.25, 0.30, 0.20, 0.12, 0.09, 0.04]

genders = ['Male', 'Female', 'Non-binary']
gender_weights = [0.52, 0.44, 0.04]

education = ["Bachelor's", "Master's", "PhD", "High School", "Associate's"]
edu_weights = [0.45, 0.30, 0.08, 0.10, 0.07]

cities = ['Mumbai', 'Bangalore', 'Delhi', 'Hyderabad', 'Chennai', 'Pune', 'Kolkata']
city_weights = [0.20, 0.25, 0.18, 0.15, 0.08, 0.09, 0.05]

employee_ids = [f"EMP{str(i).zfill(4)}" for i in range(1, N + 1)]

dept_col = np.random.choice(departments, size=N, p=dept_weights)
level_col = np.random.choice(job_levels, size=N, p=level_weights)
gender_col = np.random.choice(genders, size=N, p=gender_weights)
edu_col = np.random.choice(education, size=N, p=edu_weights)
city_col = np.random.choice(cities, size=N, p=city_weights)

age_col = np.random.normal(loc=34, scale=7, size=N).clip(22, 60).astype(int)

level_salary_base = {
    'Junior': 400000, 'Mid': 650000, 'Senior': 950000,
    'Lead': 1250000, 'Manager': 1600000, 'Director': 2200000
}
salary_col = np.array([
    int(level_salary_base[lvl] * np.random.uniform(0.85, 1.25))
    for lvl in level_col
])

# Add gender pay gap simulation (realistic ~12% gap)
salary_col = np.where(
    gender_col == 'Female',
    (salary_col * np.random.uniform(0.86, 0.96, size=N)).astype(int),
    salary_col
)

experience_col = np.clip(age_col - np.random.randint(20, 26, size=N), 0, 35)
tenure_col = np.clip(np.random.exponential(scale=3.5, size=N), 0.1, 20).round(1)

performance_col = np.random.choice(
    ['Excellent', 'Good', 'Average', 'Below Average', 'Poor'],
    size=N,
    p=[0.15, 0.35, 0.30, 0.13, 0.07]
)

satisfaction_col = np.random.choice([1, 2, 3, 4, 5], size=N, p=[0.07, 0.13, 0.25, 0.35, 0.20])

# Attrition — higher for low satisfaction & low tenure
attrition_prob = np.where(
    (satisfaction_col <= 2) | (tenure_col < 1.5),
    0.55, np.where(satisfaction_col >= 4, 0.08, 0.22)
)
attrition_col = np.array(['Yes' if np.random.rand() < p else 'No' for p in attrition_prob])

training_col = np.random.randint(0, 10, size=N)
last_promotion_col = np.random.randint(0, 8, size=N)

overtime_col = np.random.choice(['Yes', 'No'], size=N, p=[0.30, 0.70])

# Inject ~5% missing values in satisfaction and salary
missing_idx_sat = np.random.choice(N, size=int(N * 0.05), replace=False)
missing_idx_sal = np.random.choice(N, size=int(N * 0.03), replace=False)
satisfaction_float = satisfaction_col.astype(float)
salary_float = salary_col.astype(float)
satisfaction_float[missing_idx_sat] = np.nan
salary_float[missing_idx_sal] = np.nan

df = pd.DataFrame({
    'EmployeeID': employee_ids,
    'Age': age_col,
    'Gender': gender_col,
    'City': city_col,
    'Education': edu_col,
    'Department': dept_col,
    'JobLevel': level_col,
    'YearsExperience': experience_col,
    'TenureYears': tenure_col,
    'AnnualSalary': salary_float,
    'Overtime': overtime_col,
    'TrainingHours': training_col,
    'YearsSincePromotion': last_promotion_col,
    'SatisfactionScore': satisfaction_float,
    'PerformanceRating': performance_col,
    'Attrition': attrition_col
})

output_path = os.path.join(os.path.dirname(__file__), 'hr_employee_data.csv')
df.to_csv(output_path, index=False)
print(f"✅ Dataset generated: {output_path}")
print(f"   Shape: {df.shape}")
print(f"   Attrition rate: {(df['Attrition']=='Yes').mean():.1%}")
print(f"   Missing values: Salary={df['AnnualSalary'].isna().sum()}, Satisfaction={df['SatisfactionScore'].isna().sum()}")
