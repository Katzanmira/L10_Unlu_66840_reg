import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

np.random.seed(42)

x = np.random.uniform(-10, 10, 33).reshape(-1, 1)
noise = np.random.normal(0, 10, 33)
y = 0.5 * x.flatten()**2 - 2 * x.flatten() + 3 + noise

poly = PolynomialFeatures(degree=2, include_bias=False)
x_poly = poly.fit_transform(x)

model = LinearRegression().fit(x_poly, y)

print("R² Score:", model.score(x_poly, y))
print("Intercept (b0):", model.intercept_)
print("Coefficients (b1, b2):", model.coef_)

plt.scatter(x, y, color='blue', label='Original Data')

x_line = np.linspace(-11, 11, 200).reshape(-1, 1)
x_line_poly = poly.transform(x_line)
y_line = model.predict(x_line_poly)
plt.plot(x_line, y_line, color='black', label='Polynomial Fit')

x_new = np.random.uniform(-10, 10, 11).reshape(-1, 1)
x_new_poly = poly.transform(x_new)
y_pred = model.predict(x_new_poly)

plt.scatter(x_new, y_pred, color='red', label='Predictions')

plt.title("Task 08: Polynomial Regression (Generated Data)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.savefig('fig_08.png')
plt.show()
