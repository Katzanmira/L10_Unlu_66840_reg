import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

np.random.seed(42)

x = np.random.uniform(-10, 10, 127)
noise = np.random.normal(0, 5, 127)
y = 3 * x - 2 + noise

plt.scatter(x, y, color='blue', label='Original Data')

X = x.reshape(-1, 1)

model = LinearRegression().fit(X, y)

print("Intercept (b0):", model.intercept_)
print("Coefficient (b1):", model.coef_[0])
print("R² Score:", model.score(X, y))

xfit = np.linspace(-11, 11, 200).reshape(-1, 1)
yfit = model.predict(xfit)
plt.plot(xfit, yfit, color='black', label='Regression Line')

xnew = np.random.uniform(-10, 10, 23)
ypred = model.predict(xnew.reshape(-1, 1))

plt.scatter(xnew, ypred, color='red', label='Predicted Points')

plt.title("Task 03: Linear Regression on Random Data")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.savefig('fig_03.png')
plt.show()
