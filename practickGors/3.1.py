import math

# Определение функции и её производной
def f(x):
    """Вычисляет значение функции f(x) = e^(-x) + x^2 - 2."""
    return math.exp(-x) + x**2 - 2

def f_prime(x):
    """Вычисляет производную функции f(x): f'(x) = -e^(-x) + 2x."""
    return -math.exp(-x) + 2 * x

# Метод бисекции для сужения интервала
def bisection(a, b, eps):
    """
    Находит корень на интервале [a, b] методом бисекции с точностью eps.
    Возвращает приближённое значение корня и количество итераций.
    """
    if f(a) * f(b) >= 0:
        raise ValueError("Функция не меняет знак на интервале [a, b]")
    iteration = 0
    while (b - a) > eps:
        c = (a + b) / 2
        if f(c) == 0:
            return c, iteration + 1
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
        iteration += 1
        print(f"Итерация {iteration}: интервал [{a:.6f}, {b:.6f}]") #Убираем вывод итераций
    return (a + b) / 2, iteration + 1

# Метод Ньютона для уточнения корня
def newton(initial_guess, eps, max_iter=100):
    """
    Уточняет корень методом Ньютона, начиная с initial_guess.
    Точность: eps, максимальное число итераций: max_iter.
    Возвращает уточнённое значение корня и количество итераций.
    """
    x = initial_guess
    for i in range(max_iter):
        fx = f(x)
        if abs(fx) < eps:
            #print(f"Метод Ньютона сошёлся за {i+1} итераций.") #Убираем вывод итераций
            return x, i + 1
        dfx = f_prime(x)
        if dfx == 0:
            raise ValueError("Производная равна нулю. Метод Ньютона не применим.")
        x -= fx / dfx
        print(f"Итерация {i+1}: x = {x:.6f}, f(x) = {fx:.6f}") #Убираем вывод итераций
    raise ValueError("Метод Ньютона не сошёлся за указанное число итераций.")

# Поиск корней на интервалах [-1, 0] и [1, 2]
intervals = [(-1, 0), (1, 2)]
epsilon = 1e-2
epsilon2 = 1e-7

roots = []
for a, b in intervals:
    print(f"\nПоиск корня на интервале [{a}, {b}]:")
    try:
        # Шаг 1: Применяем метод бисекции
        print("\n--- Метод бисекции ---")
        approx_root, bisection_iterations = bisection(a, b, epsilon)
        print(f"Приближённое значение корня: {approx_root:.6f}")
        print(f"Метод бисекции выполнил {bisection_iterations} итераций.")
        
        # Шаг 2: Применяем метод Ньютона
        print("\n--- Метод Ньютона ---")
        try:
            refined_root, newton_iterations = newton(a, epsilon2)  # Используем 'a' в качестве начального приближения
            print(f"Уточнённое значение корня: {refined_root:.6f}")
            print(f"Метод Ньютона выполнил {newton_iterations} итераций.")
            roots.append(refined_root)
        except ValueError as e:
            print(f"Ошибка в методе Ньютона: {e}")
    except ValueError as e:
        print(f"Ошибка в методе бисекции: {e}")

print(f"\nРезультат: корни уравнения -> {[round(root, 4) for root in roots]}")