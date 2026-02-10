import pandas as pd
import numpy as np
from datetime import datetime

# Set random seed for reproducibility
np.random.seed(42)

# Number of records
n_records = 1000

# Generate synthetic diabetes data
data = {
    # Patient ID
    'PatientID': [f'PID{str(i).zfill(4)}' for i in range(1, n_records + 1)],
    
    # Basic demographic
    'Age': np.random.randint(20, 80, n_records),
    'Gender': np.random.choice(['Male', 'Female'], n_records, p=[0.48, 0.52]),
    
    # Medical history
    'Pregnancies': np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], n_records, 
                                   p=[0.3, 0.2, 0.15, 0.1, 0.08, 0.07, 0.05, 0.03, 0.01, 0.01]),
    
    # Clinical measurements
    'Glucose': np.random.normal(120, 30, n_records).clip(70, 250).astype(int),
    'BloodPressure': np.random.normal(80, 12, n_records).clip(60, 120).astype(int),
    'SkinThickness': np.random.normal(20, 5, n_records).clip(5, 45).astype(int),
    'Insulin': np.random.normal(80, 40, n_records).clip(20, 250).astype(int),
    
    # BMI calculation with some outliers
    'Height_cm': np.random.normal(165, 10, n_records).clip(140, 200).astype(int),
    'Weight_kg': np.random.normal(70, 15, n_records).clip(40, 120).astype(int),
    
    # Diabetes pedigree function (genetic risk score)
    'DiabetesPedigreeFunction': np.round(np.random.exponential(0.5, n_records).clip(0.08, 2.5), 3),
    
    # Additional health metrics
    'Cholesterol': np.random.normal(200, 40, n_records).clip(100, 300).astype(int),
    'HDL_Cholesterol': np.random.normal(50, 15, n_records).clip(20, 100).astype(int),
    'LDL_Cholesterol': np.random.normal(120, 30, n_records).clip(50, 200).astype(int),
    
    # Lifestyle factors
    'Exercise_Hours_Per_Week': np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_records,
                                               p=[0.1, 0.15, 0.2, 0.15, 0.1, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03]),
    'Smoking_Status': np.random.choice(['Non-smoker', 'Ex-smoker', 'Current'], n_records,
                                      p=[0.6, 0.25, 0.15]),
    'Alcohol_Consumption': np.random.choice(['None', 'Light', 'Moderate', 'Heavy'], n_records,
                                          p=[0.4, 0.3, 0.2, 0.1]),
    
    # Family history
    'FamilyHistory_Diabetes': np.random.choice([0, 1], n_records, p=[0.6, 0.4]),
    'FamilyHistory_HeartDisease': np.random.choice([0, 1], n_records, p=[0.7, 0.3]),
    
    # Date of measurement
    'Date_Recorded': pd.date_range(start='2023-01-01', periods=n_records, freq='H').strftime('%Y-%m-%d')
}

# Create DataFrame
df = pd.DataFrame(data)

# Calculate BMI
df['BMI'] = np.round(df['Weight_kg'] / ((df['Height_cm'] / 100) ** 2), 1)

# Create more realistic correlation between features
# Higher glucose with higher age and BMI
glucose_adjustment = (df['Age'] - 50) * 0.5 + (df['BMI'] - 25) * 2
df['Glucose'] = (df['Glucose'] + glucose_adjustment).clip(70, 250).astype(int)

# Higher blood pressure with higher age and weight
bp_adjustment = (df['Age'] - 50) * 0.3 + (df['Weight_kg'] - 70) * 0.2
df['BloodPressure'] = (df['BloodPressure'] + bp_adjustment).clip(60, 140).astype(int)

# Adjust insulin based on glucose
insulin_adjustment = (df['Glucose'] - 100) * 0.3
df['Insulin'] = (df['Insulin'] + insulin_adjustment).clip(20, 300).astype(int)

# Generate synthetic outcome with realistic probabilities
def calculate_diabetes_risk(row):
    risk_score = 0
    
    # Age factor
    if row['Age'] > 45:
        risk_score += 1
    if row['Age'] > 60:
        risk_score += 1
    
    # BMI factor
    if row['BMI'] >= 25:
        risk_score += 1
    if row['BMI'] >= 30:
        risk_score += 1
    
    # Glucose factor
    if row['Glucose'] >= 140:
        risk_score += 2
    elif row['Glucose'] >= 100:
        risk_score += 1
    
    # Blood pressure factor
    if row['BloodPressure'] >= 130:
        risk_score += 1
    
    # Family history
    if row['FamilyHistory_Diabetes'] == 1:
        risk_score += 2
    
    # Diabetes pedigree function
    if row['DiabetesPedigreeFunction'] > 0.8:
        risk_score += 1
    
    # Pregnancies (for females)
    if row['Gender'] == 'Female' and row['Pregnancies'] > 2:
        risk_score += 1
    
    # Lifestyle factors
    if row['Exercise_Hours_Per_Week'] < 2:
        risk_score += 1
    if row['Smoking_Status'] == 'Current':
        risk_score += 1
    
    # Calculate probability
    probability = 1 / (1 + np.exp(-0.5 * (risk_score - 4)))
    
    # Add some randomness
    probability += np.random.uniform(-0.2, 0.2)
    
    return 1 if probability > 0.5 else 0

# Apply the risk calculation
df['Outcome'] = df.apply(calculate_diabetes_risk, axis=1)

# Calculate additional derived metrics
df['Glucose_to_Insulin_Ratio'] = np.round(df['Glucose'] / df['Insulin'].replace(0, 1), 2)
df['Total_to_HDL_Ratio'] = np.round(df['Cholesterol'] / df['HDL_Cholesterol'].replace(0, 1), 2)

# Create risk categories
def get_risk_category(row):
    risk_factors = 0
    
    if row['Glucose'] >= 140: risk_factors += 1
    if row['BMI'] >= 30: risk_factors += 1
    if row['Age'] >= 60: risk_factors += 1
    if row['FamilyHistory_Diabetes'] == 1: risk_factors += 1
    if row['BloodPressure'] >= 140: risk_factors += 1
    
    if risk_factors >= 4:
        return 'High Risk'
    elif risk_factors >= 2:
        return 'Moderate Risk'
    else:
        return 'Low Risk'

df['Risk_Category'] = df.apply(get_risk_category, axis=1)

# Reorder columns for better readability
columns_order = [
    'PatientID', 'Date_Recorded', 'Age', 'Gender', 
    'Height_cm', 'Weight_kg', 'BMI',
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
    'DiabetesPedigreeFunction', 'Cholesterol', 'HDL_Cholesterol', 'LDL_Cholesterol',
    'Glucose_to_Insulin_Ratio', 'Total_to_HDL_Ratio',
    'Exercise_Hours_Per_Week', 'Smoking_Status', 'Alcohol_Consumption',
    'FamilyHistory_Diabetes', 'FamilyHistory_HeartDisease',
    'Risk_Category', 'Outcome'
]

df = df[columns_order]

# Save to CSV
filename = 'diabetes_data_1000_records.csv'
df.to_csv(filename, index=False)

# Display summary statistics
print("=" * 80)
print("SYNTHETIC DIABETES DATASET - 1000 RECORDS")
print("=" * 80)
print(f"Dataset saved as: {filename}")
print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print()

print("DIABETES OUTCOME DISTRIBUTION:")
print(f"  Diabetic (Outcome = 1): {df['Outcome'].sum()} ({df['Outcome'].mean()*100:.1f}%)")
print(f"  Non-Diabetic (Outcome = 0): {(df['Outcome'] == 0).sum()} ({(1-df['Outcome'].mean())*100:.1f}%)")
print()

print("GENDER DISTRIBUTION:")
for gender in df['Gender'].unique():
    count = (df['Gender'] == gender).sum()
    print(f"  {gender}: {count} ({count/len(df)*100:.1f}%)")
print()

print("RISK CATEGORY DISTRIBUTION:")
for risk in df['Risk_Category'].unique():
    count = (df['Risk_Category'] == risk).sum()
    print(f"  {risk}: {count} ({count/len(df)*100:.1f}%)")
print()

print("KEY METRICS SUMMARY:")
summary_stats = {
    'Age': df['Age'].describe(),
    'Glucose': df['Glucose'].describe(),
    'BMI': df['BMI'].describe(),
    'BloodPressure': df['BloodPressure'].describe(),
    'DiabetesPedigreeFunction': df['DiabetesPedigreeFunction'].describe()
}

for metric, stats in summary_stats.items():
    print(f"  {metric}:")
    print(f"    Mean: {stats['mean']:.1f}, Std: {stats['std']:.1f}")
    print(f"    Min: {stats['min']:.1f}, Max: {stats['max']:.1f}")
    print(f"    25th percentile: {stats['25%']:.1f}")
    print(f"    50th percentile: {stats['50%']:.1f}")
    print(f"    75th percentile: {stats['75%']:.1f}")
    print()

print("FIRST 5 RECORDS:")
print(df.head().to_string())
print()

print("COLUMNS IN THE DATASET:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2}. {col}")