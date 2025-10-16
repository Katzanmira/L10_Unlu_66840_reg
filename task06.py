import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(42)

x1 = np.random.uniform(-10, 10, 134)
x2 = np.random.uniform(-10, 10, 134)

noise = np.random.normal(0, 5, 134)
y = 4 * x1 - 2 * x2 + 3 + noise

X = np.column_stack((x1, x2))

model = LinearRegression().fit(X, y)

print("Intercept (b0):", model.intercept_)
print("Coefficients (b1, b2):", model.coef_)
print("R² Score:", model.score(X, y))

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x1, x2, y, color='blue', label='Original Data')

X1 = np.linspace(-10, 10, 50)
X2 = np.linspace(-10, 10, 50)
XX1, XX2 = np.meshgrid(X1, X2)
Z = model.coef_[0] * XX1 + model.coef_[1] * XX2 + model.intercept_

ax.plot_surface(XX1, XX2, Z, alpha=0.3, cmap='viridis')

x1_new = np.random.uniform(-10, 10, 32)
x2_new = np.random.uniform(-10, 10, 32)
X_new = np.column_stack((x1_new, x2_new))
y_pred = model.predict(X_new)

ax.scatter(x1_new, x2_new, y_pred, color='red', label='Predictions')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('Task 06: Multiple Linear Regression with Predictions')
plt.legend()
plt.savefig('fig_06.png')
plt.show()
