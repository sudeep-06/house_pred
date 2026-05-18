import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import joblib
df = pd.read_csv("../data/mumbai.csv")
df = pd.get_dummies(df, drop_first=True)
X = df.drop("price", axis=1)
y = df["price"]
X.columns = X.columns.astype(str)
X.columns = X.columns.str.replace('[', '', regex=False)
X.columns = X.columns.str.replace(']', '', regex=False)
X.columns = X.columns.str.replace('<', '', regex=False)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = XGBRegressor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
score = r2_score(y_test, predictions)
print("R2 Score:", score)
joblib.dump(model, "../xgb_model.pkl")
print("Model saved successfully")