import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

x1 = np.array([0, 5, 15, 25, 35, 45, 55, 60])
x2 = np.array([1, 1, 2, 5, 11, 15, 34, 35])
y = np.array([4, 5, 20, 14, 32, 22, 38, 43])

X = np.column_stack((x1, x2))

model = LinearRegression().fit(X, y)

print("Intercept (b0):", model.intercept_)
print("Coefficients (b1, b2):", model.coef_)
print("R² Score:", model.score(X, y))

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x1, x2, y, color='blue', label='Original Data')

X1 = np.linspace(min(x1), max(x1), 20)
X2 = np.linspace(min(x2), max(x2), 20)
XX1, XX2 = np.meshgrid(X1, X2)
Z = model.coef_[0] * XX1 + model.coef_[1] * XX2 + model.intercept_

ax.plot_surface(XX1, XX2, Z, alpha=0.4, cmap='viridis')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('Task 05: Multiple Linear Regression')

plt.savefig('fig_05.png')
plt.show()
