import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

x = np.array([5, 15, 25, 35, 45, 55])
y = np.array([5, 20, 14, 32, 22, 38])
xnew = np.arange(5)

X = x.reshape(-1, 1)

model = LinearRegression().fit(X, y)

print('b0 =', model.intercept_)
print('b1 =', model.coef_)
print('R2 =', model.score(X, y))

plt.scatter(x, y, color='blue', label='Original Data')

xnew_reshaped = xnew.reshape(-1, 1)
ypred = model.predict(xnew_reshaped)

xfit = np.linspace(min(x)-5, max(x)+5, 100).reshape(-1, 1)
yfit = model.predict(xfit)
plt.plot(xfit, yfit, color='black', label='Regression Line')

plt.scatter(xnew, ypred, color='red', label='Predictions')

plt.legend()
plt.title("Task 02: Simple Linear Regression")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.savefig('fig_02.png')
plt.show()
