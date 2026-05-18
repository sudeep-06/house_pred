import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 3. Import ML libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
# 4. Load dataset
df = pd.read_csv("Mumbai.csv")
# 5. View first rows
df.head()