import matplotlib.pyplot as plt
import numpy as np

# 生成第一张图
x = np.linspace(0, 2*np.pi, 100)
plt.plot(x, np.sin(x))
plt.title("sin(x)")
plt.show()

# 生成第二张图
plt.plot(x, np.cos(x))
plt.title("cos(x)")
plt.show()