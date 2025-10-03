"""
Программа для аппроксимации функций с помощью:
1. Разложения в ряд Фурье с вычислением коэффициентов методом Монте-Карло
2. Быстрого преобразования Фурье (FFT)
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm  # Для визуализации прогресса

# =============================================
# Реализация метода Монте-Карло для интегрирования
# =============================================
def monte_carlo_integrate(f, a, b, num_points=10000, num_runs=100):
    """
    Вычисляет интеграл функции f на интервале [a, b] методом Монте-Карло.

    Параметры:
        f (callable): Интегрируемая функция.
        a (float): Нижний предел интегрирования.
        b (float): Верхний предел интегрирования.
        num_points (int): Количество точек в одном прогоне.
        num_runs (int): Количество прогонов для усреднения.

    Возвращает:
        float: Среднее значение интеграла.
    """
    integrals = []
    for _ in tqdm(range(num_runs), desc="Интегрирование Монте-Карло"):
        x = np.random.uniform(a, b, num_points)
        integral = (b - a) * np.mean(f(x))
        integrals.append(integral)
    return np.mean(integrals)

# =============================================
# Вычисление коэффициентов ряда Фурье
# =============================================
def compute_fourier_coeffs(f, a, b, num_harmonics=10, **mc_kwargs):
    """
    Вычисляет коэффициенты Фурье для функции f на интервале [a, b].

    Параметры:
        f (callable): Анализируемая функция.
        a (float): Начало интервала.
        b (float): Конец интервала.
        num_harmonics (int): Количество гармоник.
        mc_kwargs: Параметры для метода Монте-Карло.

    Возвращает:
        tuple: (a0, an, bn) - коэффициенты Фурье.
    """
    period = b - a
    a0 = monte_carlo_integrate(f, a, b, **mc_kwargs) / period

    an, bn = [], []
    for n in tqdm(range(1, num_harmonics+1), desc="Вычисление гармоник"):
        # Коэффициенты для косинусов
        cos_integrand = lambda x: f(x) * np.cos(2*np.pi*n*(x-a)/period)
        an.append(2/period * monte_carlo_integrate(cos_integrand, a, b, **mc_kwargs))

        # Коэффициенты для синусов
        sin_integrand = lambda x: f(x) * np.sin(2*np.pi*n*(x-a)/period)
        bn.append(2/period * monte_carlo_integrate(sin_integrand, a, b, **mc_kwargs))

    return a0, np.array(an), np.array(bn)

# =============================================
# Построение частичной суммы ряда Фурье
# =============================================
def fourier_approximation(x, a0, an, bn, a, b):
    """
    Вычисляет частичную сумму ряда Фурье.

    Параметры:
        x (ndarray): Точки для вычисления.
        a0 (float): Постоянная составляющая.
        an (ndarray): Коэффициенты при косинусах.
        bn (ndarray): Коэффициенты при синусах.
        a (float): Начало интервала.
        b (float): Конец интервала.

    Возвращает:
        ndarray: Значения аппроксимации.
    """
    T = b - a
    result = a0 / 2 + np.zeros_like(x)
    omega = 2 * np.pi * np.arange(1, len(an)+1) / T
    phase = (x[:, None] - a) * omega
    
    result += np.sum(an * np.cos(phase) + bn * np.sin(phase), axis=1)
    return result

# =============================================
# Визуализация результатов
# =============================================
def plot_results(x, y_true, y_approx, title):
    """Визуализирует сравнение исходной функции и аппроксимации."""
    plt.figure(figsize=(12, 6))
    plt.plot(x, y_true, label='Исходная функция')
    plt.plot(x, y_approx, '--', linewidth=2, label='Аппроксимация')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

# =============================================
# Основной блок выполнения
# =============================================
if __name__ == "__main__":
    # Конфигурация
    a, b = -5, 5
    num_harmonics = 50
    mc_params = {'num_points': 100000, 'num_runs': 50}

    # Тестовая функция (пилообразная)
    def f(x):
        return x - np.floor(x)

    # Вычисление коэффициентов Фурье
    a0, an, bn = compute_fourier_coeffs(f, a, b, num_harmonics, **mc_params)

    # Генерация данных для графиков
    x = np.linspace(a, b, 2000)
    y_true = f(x)
    y_approx = fourier_approximation(x, a0, an, bn, a, b)

    # Визуализация
    plot_results(x, y_true, y_approx, 
                f'Аппроксимация рядом Фурье ({num_harmonics} гармоник)')

    # FFT анализ
    N = 2048  # Увеличено для лучшего разрешения
    x_fft = np.linspace(a, b, N, endpoint=False)
    y_fft = f(x_fft)

    # Вычисление FFT и спектра
    fft_vals = np.fft.fft(y_fft)
    freqs = np.fft.fftfreq(N, d=(b-a)/N)

    # Визуализация спектра
    plt.figure(figsize=(12, 6))
    plt.plot(freqs[:N//2], np.abs(fft_vals[:N//2]))
    plt.title('Амплитудный спектр (FFT)')
    plt.xlabel('Частота [Гц]')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    plt.show()