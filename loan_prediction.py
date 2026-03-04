import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load the dataset
df = pd.read_csv('train.csv')
print("First 5 rows of the dataset:")
print(df.head())

# Clean missing values
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Encode text columns
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
df['Married'] = le.fit_transform(df['Married'])
df['Dependents'] = le.fit_transform(df['Dependents'])
df['Education'] = le.fit_transform(df['Education'])
df['Self_Employed'] = le.fit_transform(df['Self_Employed'])
df['Property_Area'] = le.fit_transform(df['Property_Area'])
df['Loan_Status'] = le.fit_transform(df['Loan_Status'])

# Split data
X = df.drop(columns=['Loan_ID', 'Loan_Status'])
y = df['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTraining size:", X_train.shape)
print("Testing size:", X_test.shape)

# Build the model
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("\nModel Training Complete! ✅")
print("Model is ready to make predictions!")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test)

print("Accuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import numpy as np

new_applicant = pd.DataFrame([[1, 1, 0, 0, 0, 5000, 2000, 150, 360, 1, 2]],
               columns=['Gender', 'Married', 'Dependents', 'Education',
                        'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
                        'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
                        'Property_Area'])

new_applicant_scaled = scaler.transform(new_applicant)

prediction = model.predict(new_applicant_scaled)

if prediction[0] == 1:
    print("\n✅ LOAN APPROVED!")
    print("This applicant is eligible for the loan.")
else:
    print("\n❌ LOAN REJECTED!")
    print("This applicant is not eligible for the loan.")

import matplotlib.pyplot as plt
import seaborn as sns

df_viz = pd.read_csv('train.csv')

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Loan Prediction Analysis', fontsize=16, fontweight='bold')

# Graph 1 - Loan Approval Count
sns.countplot(x='Loan_Status', hue='Loan_Status', data=df_viz, 
              palette=['#FF6B6B', '#51CF66'], ax=axes[0], legend=False)
axes[0].set_title('Loan Approval vs Rejection')
axes[0].set_xlabel('Loan Status (N=Rejected, Y=Approved)')
axes[0].set_ylabel('Count')

# Graph 2 - Credit History vs Loan Status
sns.countplot(x='Credit_History', hue='Loan_Status', data=df_viz, 
              palette=['#FF6B6B', '#51CF66'], ax=axes[1])
axes[1].set_title('Credit History vs Loan Status')
axes[1].set_xlabel('Credit History (0=Bad, 1=Good)')
axes[1].set_ylabel('Count')

# Graph 3 - Income vs Loan Status
sns.boxplot(x='Loan_Status', y='ApplicantIncome', hue='Loan_Status',
            data=df_viz, palette=['#FF6B6B', '#51CF66'], ax=axes[2], legend=False)
axes[2].set_title('Applicant Income vs Loan Status')
axes[2].set_xlabel('Loan Status (N=Rejected, Y=Approved)')
axes[2].set_ylabel('Applicant Income')

plt.tight_layout()
plt.savefig('loan_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print(" Graphs saved as loan_analysis.png")