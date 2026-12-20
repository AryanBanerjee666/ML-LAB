import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
url="https://raw.githubusercontent.com/AryanBanerjee666/ML-LAB/main/EXPERIMENT-4/house_prices_dataset.csv"
df = pd.read_csv("house_prices_dataset.csv")

X = df[["square_feet", "num_rooms", "age", "distance_to_city(km)"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
y_pred_lin=linear_model.predict(X_test)
linear_r2 = r2_score(y_test,y_pred_lin)

poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

polynomial_model = LinearRegression()
polynomial_model.fit(X_train_poly, y_train)
y_pred_poly = polynomial_model.predict(X_test_poly)
polynomial_r2 = r2_score(y_test,y_pred_poly)

print(f"Linear Regression R2: {linear_r2:.4f}")
print(f"Polynomial Regression R2: {polynomial_r2:.4f}")

