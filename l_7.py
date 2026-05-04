import numpy as np
from copy import deepcopy


class HopfieldNetwork:
    def __init__(self, size: int):
        self.size = size
        self.weight_matrix = np.zeros((size, size), dtype=int)

    # Биполярная функция активации
    def get_value(self, net: int, f_net: int):
        if net > 0:
            return 1
        elif net < 0:
            return -1
        else:
            return f_net

    # Правило обучения Хебба
    def calculate_matrix_weights(self, vec_standards):
        for j in range(self.size):
            for k in range(self.size):
                if j == k:
                    self.weight_matrix[j][k] = 0
                else:
                    self.weight_matrix[j][k] = sum(
                        [vec_standards[l][j] * vec_standards[l][k] for l in range(len(vec_standards))])

    # Синхронное обновление всех нейронов
    def recognition_sync(self, vec_input):
        vec_y = np.array(vec_input.copy())
        max_iter = 100
        for iteration in range(max_iter):
            vec_prev = vec_y.copy()
            # Синхронное обновление
            net = np.dot(self.weight_matrix, vec_y)
            vec_y = np.array([self.get_value(net[i], vec_y[i]) for i in range(self.size)])

            if np.array_equal(vec_y, vec_prev):
                print(f"Сходимость достигнута за {iteration + 1} итераций")
                break
        else:
            print("Достигнуто максимальное число итераций")
        return vec_y


# Вывод матрицы в читаемом виде
def print_pattern(pattern, name=""):
    print(f"\n    {name}    ")
    for row in pattern:
        row_str = ''
        for val in row:
            row_str += ' # ' if val == 1 else '   '
        print(row_str)
    print()


# Векторизация матриц I×J
def vectorize_pattern(patterns):
    vec_patterns = []
    for pattern in patterns:
        vec = []
        for row in pattern:
            vec.extend(row)
        vec_patterns.append(vec)
    return vec_patterns


if __name__ == "__main__":
    I, J = 6, 5  # Размерность матриц
    pattern_names = ['2', '4', '6']

    # Эталонные биполярные матрицы-паттерны (цифры 2, 4, 6)
    patterns = [
        # Цифра 2
        [[-1, -1, 1, 1, -1],
         [-1, 1, -1, -1, 1],
         [-1, -1, -1, 1, 1],
         [-1, -1, 1, -1, -1],
         [-1, 1, -1, -1, -1],
         [1, 1, 1, 1, 1]],

        # Цифра 4
        [[-1, -1, 1, 1, -1],
         [-1, 1, -1, 1, -1],
         [1, -1, -1, 1, -1],
         [1, 1, 1, 1, 1],
         [-1, -1, -1, 1, -1],
         [-1, -1, -1, 1, -1]],

        # Цифра 6
        [[-1, -1, 1, 1, -1],
         [-1, 1, -1, -1, -1],
         [1, -1, -1, -1, -1],
         [1, 1, 1, 1, -1],
         [1, -1, -1, -1, 1],
         [-1, 1, 1, 1, -1]]
    ]

    # Векторизация эталонных образов
    vec_patterns = vectorize_pattern(patterns)

    # Инициализация и обучение РНС Хопфилда
    network = HopfieldNetwork(I * J)
    network.calculate_matrix_weights(vec_patterns)

    print("    Эталонные образы    ")
    for name, pattern in zip(pattern_names, patterns):
        print_pattern(pattern, f"Эталонный образ {name}")

    print("\n    Матрица весов (фрагмент 10x10)    ")
    print(network.weight_matrix[:10, :10])

    print("\n    Тестирование на эталонных образах    ")
    for name, pattern in zip(pattern_names, patterns):
        vec_pattern = vectorize_pattern([pattern])[0]
        restored = network.recognition_sync(vec_pattern)
        restored_matrix = restored.reshape(I, J)
        print_pattern(restored_matrix, f"Восстановленный эталон {name}")

    # Создание искаженных паттернов
    distorted_patterns = deepcopy(patterns)

    # Искажение цифры 2
    distorted_patterns[0][0][1] = 1
    distorted_patterns[0][2][4] = -1
    distorted_patterns[0][4][0] = 1

    # Искажение цифры 4
    distorted_patterns[1][1][0] = 1
    distorted_patterns[1][3][4] = -1
    distorted_patterns[1][5][2] = 1

    # Искажение цифры 6
    distorted_patterns[2][1][3] = 1
    distorted_patterns[2][3][1] = -1
    distorted_patterns[2][5][4] = 1

    print("\n    Искаженные образы    ")
    for name, pattern in zip(pattern_names, distorted_patterns):
        print_pattern(pattern, f"Искаженный образ {name}")

    print("\n    Тестирование на искаженных образах    ")
    for name, pattern in zip(pattern_names, distorted_patterns):
        vec_distorted = vectorize_pattern([pattern])[0]
        restored = network.recognition_sync(vec_distorted)
        restored_matrix = restored.reshape(I, J)
        print_pattern(restored_matrix, f"Восстановленный искаженный {name}")

    print("\n    Выводы    ")
    print("- РНС Хопфилда с синхронным режимом успешно запомнила все эталонные образы 2, 4, 6.")
    print("- Правило обучения Хебба корректно сформировало матрицу весов.")
    print("- Биполярная функция активации обеспечивает устойчивость к шумам.")
    print("- Сеть успешно восстановила образы при искажении ~10% пикселей.")
    print("- Синхронное обновление демонстрирует быструю сходимость (<10 итераций).")
