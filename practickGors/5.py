import numpy as np
import matplotlib.pyplot as plt


def monte_carlo(f, a, b, N=10000, P=100):
    integrals = []
    for _ in range(P):
        # Генерируем N случайных точек в интервале [a, b]
        x = np.random.uniform(a, b, N)

        # Вычисляем значение функции в точках
        y = f(x)

        # Оценка интеграла для текущего прогона
        integral = (b - a) * np.mean(y)
        integrals.append(integral)

    # Возвращаем среднее значение по всем прогонам
    return np.mean(integrals)


def fourier_coefficients(f, a, b, num_coeffs, N=10000, P=100):
    T = b - a  # Период функции (длина интервала)

    # Вычисляем постоянную составляющую a0
    a0 = monte_carlo(f, a, b, N, P) / T

    an = []
    bn = []

    for n in range(1, num_coeffs + 1):
        integrand = lambda x: f(x) * np.cos(2 * np.pi * n * (x - a) / T)
        an_val = 2 / T * monte_carlo(integrand, a, b, N, P)
        an.append(an_val)

        integrand = lambda x: f(x) * np.sin(2 * np.pi * n * (x - a) / T)
        bn_val = 2 / T * monte_carlo(integrand, a, b, N, P)
        bn.append(bn_val)

    return a0, an, bn


def fourier_series(x, a0, an, bn, a, b, num_coeffs):
    """
    Вычисляет частичную сумму ряда Фурье в точках x

    Параметры:
    x - массив точек для вычисления
    a0, an, bn - коэффициенты Фурье
    a, b - границы исходного интервала
    num_coeffs - количество используемых гармоник

    Возвращает:
    Массив значений частичной суммы ряда
    """
    T = b - a
    result = a0 / 2  # Начальное значение - половина постоянной составляющей

    # Суммируем вклад каждой гармоники
    for n in range(1, num_coeffs + 1):
        omega = 2 * np.pi * n / T  # Угловая частота гармоники
        # Добавляем вклад n-ой гармоники
        result += an[n - 1] * np.cos(omega * (x - a)) + bn[n - 1] * np.sin(omega * (x - a))

    return result


# =============================================
# Основная часть программы
# =============================================
if __name__ == "__main__":
    # Параметры анализа
    a = -5  # Начало интервала
    b = 5  # Конец интервала
    num_coeffs = 10  # Количество используемых гармоник


    #    def f(x):
    #        return np.exp(-5 * x**2)  # Колоколообразная кривая
    #        return x
    def f(x):
        return x  # Повторяющийся пилообразный паттерн


    #    def f(x):
    #        return np.sin(2 * np.pi * x) * np.exp(-x**2) # Затухающие колебания

    # Вычисление коэффициентов Фурье
    print("Вычисление коэффициентов Фурье...")
    a0, an, bn = fourier_coefficients(f, a, b, num_coeffs)

    # Подготовка данных для графиков
    x_vals = np.linspace(a, b, 10000)  # Точки для построения графиков
    y_true = f(x_vals)  # Истинные значения функции
    y_fourier = fourier_series(x_vals, a0, an, bn, a, b, num_coeffs)

    # =============================================
    # Визуализация результатов: ряд Фурье
    # =============================================
    plt.figure(figsize=(12, 6))
    plt.plot(x_vals, y_true, label='Исходная функция')
    plt.plot(x_vals, y_fourier, '--',
             label=f'Аппроксимация ({num_coeffs} гармоник)')
    plt.legend()
    plt.title('Аппроксимация рядом Фурье')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(True)
    plt.xlim(a+0.4, b-0.4)  # Явно задаем пределы оси x

    # =============================================
    # Быстрое преобразование Фурье (FFT)
    # =============================================
    # Параметры для FFT
    N = 128  # Количество точек дискретизации

    # Дискретизация сигнала
    x_fft = np.linspace(a, b, N, endpoint=False)  # Равномерная сетка
    y_fft = f(x_fft)  # Дискретные значения

    # Выполнение FFT
    fft_result = np.fft.fft(y_fft)  # Комплексный спектр
    freq = np.fft.fftfreq(N, d=(b - a) / N)  # Соответствующие частоты

    # Визуализация амплитудного спектра
    plt.figure(figsize=(12, 6))
    plt.plot(freq[:N // 2], np.abs(fft_result[:N // 2]))  # Только положительные частоты
    plt.title('Амплитудный спектр (FFT)')
    plt.xlabel('Частота [Гц]')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    plt.xlim(freq[0], freq[N//2 -1])  #Установка лимитов для графика FFT

    # Отображение всех графиков
    plt.show()