
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("house_prices_dataset.csv")

X = df[["square_feet", "num_rooms", "age", "distance_to_city(km)"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)

new_house = {
    "square_feet": [2200],
    "num_rooms": [3],
    "age": [10],
    "distance_to_city(km)": [5]
}

new_house = pd.DataFrame(new_house)

predicted_price = model.predict(new_house)

print("\nPredicted House Price:", predicted_price[0])

