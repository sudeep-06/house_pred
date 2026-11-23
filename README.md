# Mumbai House Price Prediction

A machine learning project that predicts house prices in Mumbai using property details such as area, location, bedrooms, bathrooms, parking, and furnishing status.

## Dataset

The project uses `data/mumbai.csv`, containing Mumbai property listings with the following types of features:

- Area
- Address and location
- Bedrooms and bathrooms
- Balcony and parking
- Furnishing status
- Property status
- Building type
- Latitude and longitude
- Price per square foot

The target variable is `price`.

## Models

The project includes:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

The trained XGBoost model is saved as `xgb_model.pkl`.

## Project Structure

```text
house_pred/
├── data/
│   └── mumbai.csv
├── notebook/
│   └── House_Price_pred.ipynb
├── src/
│   ├── train.py
│   └── pred.py
├── requirements.txt
├── xgb_model.pkl
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/sudeep-06/house_pred.git
cd house_pred
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Train the Model

From the project root:

```bash
python src/train.py
```

The training script:

1. Loads `data/mumbai.csv`
2. Converts categorical features using one-hot encoding
3. Splits the data into 80% training and 20% testing sets
4. Trains an `XGBRegressor`
5. Calculates the R² score
6. Saves the model as `xgb_model.pkl`

## Notebook

The data exploration and preprocessing workflow is available in:

```text
notebook/House_Price_pred.ipynb
```

Open it with Jupyter Notebook:

```bash
jupyter notebook notebook/House_Price_pred.ipynb
```

## Model Evaluation

The current training script evaluates the model using R²:

```python
r2_score(y_test, predictions)
```

Additional useful metrics can include Mean Absolute Error and Root Mean Squared Error.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib

## Author

[Sudeep](https://github.com/sudeep-06)
