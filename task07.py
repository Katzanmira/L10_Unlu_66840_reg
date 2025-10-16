import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

x = np.array([5, 15, 25, 35, 45, 55]).reshape((-1, 1))
y = np.array([15, 11, 2, 8, 25, 32])

poly = PolynomialFeatures(degree=2, include_bias=False)
x_poly = poly.fit_transform(x)

model = LinearRegression().fit(x_poly, y)

print("R² Score:", model.score(x_poly, y))
print("Intercept (b0):", model.intercept_)
print("Coefficients (b1, b2):", model.coef_)

y_pred = model.predict(x_poly)

plt.scatter(x, y, color='blue', label='Original Data')
plt.scatter(x, y_pred, color='red', label='Predicted Points')

x_curve = np.linspace(4, 60, 200).reshape(-1, 1)
x_curve_poly = poly.transform(x_curve)
y_curve = model.predict(x_curve_poly)

plt.plot(x_curve, y_curve, color='black', label='Polynomial Fit')
plt.title("Task 07: Polynomial Regression (Degree 2)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.savefig('fig_07.png')
plt.show()
