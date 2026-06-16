import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Sample dataset
data = {
    'StudyHours': [2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 95, 98],
    'Marks': [40, 45, 50, 55, 65, 70, 80, 90, 95]
}

df = pd.DataFrame(data)

# Features and target
X = df[['StudyHours', 'Attendance']]
y = df['Marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# New student prediction
study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))

prediction = model.predict([[study_hours, attendance]])

print("Predicted Marks:", round(prediction[0], 2))