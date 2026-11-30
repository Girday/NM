"""
3.4. Вычислить первую и вторую производные таблично заданной
функции y_i = f(x_i), i = 0, 1, 2, 3, 4, в точке x = X*.

Вариант 7.
X* = 0.2.
i      0       1       2       3       4
x_i   -0.2     0.0     0.2     0.4     0.6
y_i    1.7722  1.5708  1.3694  1.1593  0.9273
"""

from math import sqrt


def differentiate(x, y, i):
    """Дифференцирует квадратичный многочлен по трём узлам вокруг x[i]."""

    if len(x) != len(y) or not 0 < i < len(x) - 1:
        raise ValueError(
            "Нужны значения функции в точке и в двух соседних узлах.")

    h_left = x[i] - x[i - 1]
    h_right = x[i + 1] - x[i]
    if min(h_left, h_right) <= 0:
        raise ValueError("Соседние узлы должны строго возрастать.")

    left = (y[i] - y[i - 1]) / h_left
    right = (y[i + 1] - y[i]) / h_right
    second_difference = (right - left) / (h_left + h_right)

    first = left + second_difference * h_left
    second = 2 * second_difference

    return left, right, first, second


def main():
    """Считает производные по таблице и сравнивает их с эталоном."""

    x = [-0.2, 0.0, 0.2, 0.4, 0.6]
    y = [1.7722, 1.5708, 1.3694, 1.1593, 0.9273]
    point = 0.2

    if len(x) != len(y) or point not in x:
        raise ValueError(
            "Точка расчёта должна быть узлом таблицы со значениями функции.")
    i = x.index(point)

    has_left = i > 0 and x[i - 1] < x[i]
    has_right = i < len(x) - 1 and x[i] < x[i + 1]
    has_both = has_left and has_right

    print(f"\n3.4. Вариант 7. Производные в точке X* = {point:g}")
    print(f"Левая оценка доступна: {'да' if has_left else 'нет'}")
    print(f"Правая оценка доступна: {'да' if has_right else 'нет'}")
    print(f"Центральная оценка доступна: {'да' if has_both else 'нет'}")
    if not has_both:
        return

    left, right, first, second = differentiate(x, y, i)

    exact_first = -1 / sqrt(1 - point ** 2)
    exact_second = -point / (1 - point ** 2) ** 1.5

    print(f"\nУзлы для расчёта: {x[i-1:i+2]}\n")
    print(f"Наклон левой секущей: {left:.4f}, правой: {right:.4f}\n")
    print(f"f'({point:g}) ≈ {first:.4f}")
    print(f"f''({point:g}) ≈ {second:.4f}\n")
    print(
        f"Эталон arccos(x): f' = {exact_first:.4f}, f'' = {exact_second:.4f}\n")
    print("Абсолютные ошибки по сравнению с arccos(x): "
          f"{abs(first - exact_first):.3e}, {abs(second - exact_second):.3e}\n")


if __name__ == "__main__":
    main()
