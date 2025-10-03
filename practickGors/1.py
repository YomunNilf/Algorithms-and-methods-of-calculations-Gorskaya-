import numpy as np

def f(x):
    return 1 / (0.5 * np.sin(x) + 3 * np.cos(x))**2

# 1. Метод Симпсона с контролем погрешности по Рунге
def simpson_runge(f, a, b, eps):
    n = 2
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    S_prev = (h / 3) * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2::2]) + y[-1])
    print(f"Итерация 1: n={n}, интеграл={S_prev:.6f}")

    n *= 2
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    S_curr = (h / 3) * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2::2]) + y[-1])
    error = abs(S_curr - S_prev) / 15
    print(f"Итерация 2: n={n}, интеграл={S_curr:.6f}, оценка погрешности={error:.6f}")

    iteration = 3
    while error > eps:
        S_prev = S_curr
        n *= 2
        h = (b - a) / n
        x = np.linspace(a, b, n + 1)
        y = f(x)
        S_curr = (h / 3) * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2::2]) + y[-1])
        error = abs(S_curr - S_prev) / 15
        print(f"Итерация {iteration}: n={n}, интеграл={S_curr:.6f}, оценка погрешности={error:.6f}")
        iteration += 1

    integral = S_curr + (S_curr - S_prev) / 15
    return integral

import numpy as np

def monte_carlo(f, a, b, N=100000, P=1000):
    integrals_list = []  # Список для хранения результатов каждого прогона

    for p in range(1, P + 1):
        x = np.random.uniform(a, b, N)
        y = f(x)
        integral = (b - a) * np.mean(y)
        integrals_list.append(integral)
        print(f"Прогон {p}: интеграл={integral:.6f}")

    # Вычисление среднего значения интеграла
    avg_Sk = np.mean(integrals_list)
    
    # Вычисление среднего квадратов интегралов
    avg_Sk_squared = np.mean(np.square(integrals_list))
    
    # Стандартное отклонение (корень)
    std_deviation = np.sqrt(np.abs(avg_Sk_squared - avg_Sk**2))
    
    print(f"Среднее значение интеграла по {P} прогонам: {avg_Sk:.6f}")
    print(f"Стандартное отклонение средних: {std_deviation:.6f}")
    print(F"Значение интеграла: {avg_Sk - std_deviation} - {avg_Sk + std_deviation}")


# 3. Адаптивный метод Симпсона
def adaptive_simpson_recursive(f, a, b, eps, whole, fa, fb, fc, depth):
    c = (a + b) / 2
    h = b - a
    d = (a + c) / 2
    e = (c + b) / 2
    fd = f(d)
    fe = f(e)
    left = (c - a) * (fa + 4*fd + fc) / 6
    right = (b - c) * (fc + 4*fe + fb) / 6
    total = left + right
    error = abs(total - whole)
    print(f"Глубина {depth}: [{a:.5f}, {b:.5f}], интеграл={total:.6f}, погрешность={error:.6f}")

    if error <= 15 * eps * (h / (b - a)):
        return total + (total - whole) / 15
    else:
        left_part = adaptive_simpson_recursive(f, a, c, eps/2, left, fa, fc, fd, depth+1)
        right_part = adaptive_simpson_recursive(f, c, b, eps/2, right, fc, fb, fe, depth+1)
        return left_part + right_part

def adaptive_simpson(f, a, b, eps):
    c = (a + b) / 2
    fa = f(a)
    fb = f(b)
    fc = f(c)
    whole = (b - a) * (fa + 4*fc + fb) / 6
    print(f"Начальный интервал: [{a}, {b}], интеграл={whole:.6f}")
    return adaptive_simpson_recursive(f, a, b, eps, whole, fa, fb, fc, 1)

# Параметры
a = -1.1
b = 1.5
eps = 1e-4


# print("Метод Симпсона с контролем по Рунге:")
# integral_simpson = simpson_runge(f, a, b, eps)
# print(f"Результат метода Симпсона: {integral_simpson:.6f}\n")

print("Метод Монте-Карло:")
integral_mc = monte_carlo(f, a, b)


# print("Адаптивный метод Симпсона:")
# integral_adaptive = adaptive_simpson(f, a, b, eps)
# print(f"Результат адаптивного метода Симпсона: {integral_adaptive:.6f}\n")