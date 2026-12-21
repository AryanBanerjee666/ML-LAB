import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

k_values = range(1, 16)
results = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append((k, accuracy))
    print(f"K = {k}, Accuracy = {accuracy:.4f}")

best_k = list(k_values)[results.index(max(results))]

print("\nOptimal K:", best_k)
print("Best Accuracy:", max(results))

plt.plot(k_values, results, marker='o')
plt.xlabel("K ")
plt.ylabel("Accuracy")
plt.title(" K vs Accuracy")
plt.xticks(k_values)
plt.grid(True)
plt.show()
