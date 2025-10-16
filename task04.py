import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(0)

x1 = 10 * np.random.rand(100)
x2 = 10 * np.random.rand(100)

y = 2 * x1 + 3 * x2 - 3 + np.random.rand(100) * 10

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x1, x2, y, c=y, cmap='PuBu', label='Original Data')

X = np.hstack((x1.reshape(-1, 1), x2.reshape(-1, 1)))

model = LinearRegression().fit(X, y)

print("Intercept (b0):", model.intercept_)
print("Coefficients (b1, b2):", model.coef_)
print("R² Score:", model.score(X, y))

X1 = np.linspace(0, 10, 100)
X2 = np.linspace(0, 10, 100)
XX1, XX2 = np.meshgrid(X1, X2)

Z = model.coef_[0] * XX1 + model.coef_[1] * XX2 + model.intercept_

ax.plot_surface(XX1, XX2, Z, cmap='viridis', alpha=0.3)

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('Task 04: Multiple Linear Regression Surface')

plt.savefig('fig_04.png')
plt.show()
