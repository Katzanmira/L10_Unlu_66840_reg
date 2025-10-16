import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

np.random.seed(0)

x = 10 * np.random.rand(50)
y = 2 * x - 1 + np.random.rand(50) * 6
plt.scatter(x, y, color='b')

X = x[:, np.newaxis]
print("X shape:", X.shape)

model = LinearRegression().fit(X, y)

print('b0 =', model.intercept_)
print('b1 =', model.coef_)
print('R2 =', model.score(X, y))

xfit = np.linspace(-1, 11)
yfit = model.predict(xfit[:, np.newaxis])
plt.plot(xfit, yfit, color='black')

np.random.seed()
xnew = 10 * np.random.rand(10)
ypred = model.predict(xnew.reshape(-1, 1))
plt.scatter(xnew, ypred, color='r')

plt.savefig('fig_01.png')
plt.show()
