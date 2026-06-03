import pandas as pd
import numpy as np
import os

# Create dataset directory if it doesn't exist
os.makedirs('dataset', exist_ok=True)

# Generate 400 rows of mock data
np.random.seed(42)
n_samples = 400

person_ids = np.arange(1, n_samples + 1)
genders = np.random.choice(['Male', 'Female'], n_samples)
ages = np.random.randint(20, 65, n_samples)
occupations = np.random.choice(['Software Engineer', 'Doctor', 'Sales Representative', 'Teacher', 'Nurse', 'Engineer', 'Accountant', 'Scientist', 'Manager'], n_samples)
sleep_durations = np.round(np.random.uniform(5.0, 9.0, n_samples), 1)
quality_of_sleeps = np.random.randint(4, 10, n_samples)
physical_activity_levels = np.random.randint(30, 90, n_samples)
stress_levels = np.random.randint(3, 9, n_samples)
bmi_categories = np.random.choice(['Underweight', 'Normal', 'Overweight', 'Obese'], n_samples, p=[0.05, 0.5, 0.3, 0.15])
blood_pressures = [f"{np.random.randint(110, 140)}/{np.random.randint(70, 95)}" for _ in range(n_samples)]
heart_rates = np.random.randint(65, 85, n_samples)
daily_steps = np.random.randint(3000, 10000, n_samples)
sleep_disorders = np.random.choice(['No Disorder', 'Sleep Apnea', 'Insomnia'], n_samples, p=[0.6, 0.2, 0.2])

df = pd.DataFrame({
    'Person ID': person_ids,
    'Gender': genders,
    'Age': ages,
    'Occupation': occupations,
    'Sleep Duration': sleep_durations,
    'Quality of Sleep': quality_of_sleeps,
    'Physical Activity Level': physical_activity_levels,
    'Stress Level': stress_levels,
    'BMI Category': bmi_categories,
    'Blood Pressure': blood_pressures,
    'Heart Rate': heart_rates,
    'Daily Steps': daily_steps,
    'Sleep Disorder': sleep_disorders
})

# Add some structured relationships to make model training realistic
# Lower sleep duration -> higher chance of Insomnia or Sleep Apnea
df.loc[df['Sleep Duration'] < 6.0, 'Sleep Disorder'] = np.random.choice(['Insomnia', 'Sleep Apnea'], sum(df['Sleep Duration'] < 6.0))
# Higher BMI -> higher chance of Sleep Apnea
df.loc[df['BMI Category'] == 'Obese', 'Sleep Disorder'] = 'Sleep Apnea'
# High stress -> Insomnia
df.loc[df['Stress Level'] > 7, 'Sleep Disorder'] = 'Insomnia'

df.to_csv('dataset/Sleep_health_and_lifestyle_dataset.csv', index=False)
print("Dataset created successfully at dataset/Sleep_health_and_lifestyle_dataset.csv")
