import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
import pickle
import warnings

warnings.filterwarnings("ignore")

print("Loading dataset...")
df = pd.read_csv("Customer_support_data.csv")


if 'CSAT Score' in df.columns:
    df.rename(columns={'CSAT Score': 'CSAT_SCORE'}, inplace=True)


cat_cols = ['channel_name', 'category', 'Sub-category', 'Customer_City',
            'Product_category', 'Agent_name', 'Supervisor', 'Manager',
            'Agent Shift', 'Tenure Bucket']
for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown')


num_cols = ['Item_price', 'connected_handling_time']
for col in num_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

for col in ['order_date_time', 'Issue_reported at']:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')


if 'order_date_time' in df.columns and 'Issue_reported at' in df.columns:
    df['Response_Time'] = (df['Issue_reported at'] - df['order_date_time']).dt.total_seconds() / 60
    df['Response_Time'] = df['Response_Time'].fillna(df['Response_Time'].median())
else:
    df['Response_Time'] = df.get('Response_Time', pd.Series(np.zeros(len(df))))

df = df.drop(columns=['order_date_time', 'Issue_reported at'], errors='ignore')


encoders = {}
for col in cat_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le


X = df.drop(['Unique id', 'Order_id', 'Customer Remarks', 'Survey_response_Date',
             'issue_responded', 'CSAT_SCORE'], axis=1, errors='ignore')
y = df['CSAT_SCORE'] - 1  

print(" Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
numeric_features = [c for c in num_cols if c in X.columns] + ['Response_Time']
X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
}

print(" Training models...")
results = {}
for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"{name}  Accuracy: {acc:.4f}")
    except Exception as e:
        print(f"{name}  Failed: {e}")


if not results:
    raise RuntimeError("All models failed! Check preprocessing!")

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\n Best Model: {best_model_name} (Accuracy: {results[best_model_name]:.4f})")

with open("best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("encoders.pkl", "wb") as f:
    pickle.dump({"encoders": encoders, "scaler": scaler, "numeric_features": numeric_features}, f)

print("\n Model and encoders saved successfully!")
