import numpy as np
import matplotlib.pyplot as plt
import itertools
from prettytable import PrettyTable


def line_plot(x_data, y_data, x_label="", y_label="", title=""):
    _, ax = plt.subplots()
    ax.plot(x_data, y_data, lw=2, marker='o', color='#539caf', alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    plt.grid()
    plt.show()


def boolean_func(vec_x):
    return (vec_x[0] or vec_x[1] or vec_x[2]) and (vec_x[1] or vec_x[2] or vec_x[3])


def hamming_distance(vec_f, vec_y):
    return sum(int(f) != int(y) for f, y in zip(vec_f, vec_y))


class TruthTable:
    def __init__(self, n: int):
        self.number_variables = n

    def bin_generation(self):
        return [self.int_to_byte(i) for i in range(2 ** self.number_variables)]

    def int_to_byte(self, x):
        vec = [0] * self.number_variables
        i = self.number_variables - 1
        while x > 0:
            vec[i] = x % 2
            x //= 2
            i -= 1
        return vec

    def init_parameters(self):
        vec_x = self.bin_generation()
        vec_f = [int(boolean_func(x)) for x in vec_x]
        vec_j1 = [x for x, f in zip(vec_x, vec_f) if f]
        vec_j0 = [x for x, f in zip(vec_x, vec_f) if not f]
        return vec_x, vec_f, vec_j1 if len(vec_j1) < len(vec_j0) else vec_j0


class ActivationFunction:
    def __init__(self, type_fa: str):
        self.type = type_fa
        self.net = 0.0

    def get_value(self, net: float):
        self.net = net
        if self.type == '1':
            return 1 if net >= 0 else 0
        elif self.type == '4':
            return 0.5 * (np.tanh(net) + 1)
        else:
            raise ValueError("Unknown activation type")

    def get_derivative(self):
        if self.type == '1':
            return 1.0
        elif self.type == '4':
            return 1 / (2 * (np.cosh(self.net) ** 2))
        else:
            raise ValueError("Unknown activation type")

    def binarize(self, value):
        return 1 if value >= 0.5 else 0


class RBFNeuron:
    def __init__(self, count_centers: int, vec_centers: list, func: ActivationFunction, bias=1.0):
        self.weights = [0.0] * (count_centers + 1)
        self.centers = vec_centers
        self.function = func
        self.bias = bias

    def calculate(self, inputs_set: list):
        vec_fi = [self.bias]
        net = self.weights[0]
        for j, center in enumerate(self.centers):
            tmp_sum = sum((inputs_set[i] - center[i]) ** 2 for i in range(len(inputs_set)))
            fi_x = np.exp(-tmp_sum)
            vec_fi.append(fi_x)
            net += self.weights[j + 1] * fi_x

        out_raw = self.function.get_value(net)
        out_bin = self.function.binarize(out_raw) if self.function.type == '4' else out_raw
        return int(out_bin), vec_fi, out_raw

    def correct_weights(self, learning_rate: float, delta: float, vec_fi: list):
        derivative = self.function.get_derivative()
        for j in range(len(self.weights)):
            self.weights[j] += learning_rate * delta * vec_fi[j] * derivative

    def reset(self):
        self.weights = [0.0] * len(self.weights)


def get_real_function(vec_weights, vec_sets, vec_centers, func: ActivationFunction):
    vec_y = []
    for x in vec_sets:
        net = vec_weights[0]
        for j, center in enumerate(vec_centers):
            tmp_sum = sum((x[i] - center[i]) ** 2 for i in range(len(x)))
            fi_x = np.exp(-tmp_sum)
            net += vec_weights[j + 1] * fi_x

        out_raw = func.get_value(net)
        out_bin = func.binarize(out_raw) if func.type == '4' else out_raw
        vec_y.append(int(out_bin))
    return vec_y


def learning(vec_func, vec_centers, vec_sets, func: ActivationFunction, learning_rate=0.3, full_set=False):
    vec_error = []
    neuron = RBFNeuron(len(vec_centers), vec_centers, func)

    if full_set:
        table = PrettyTable(['K', 'W', 'Y', 'E'])
        for epoch in range(100):
            epoch_errors = 0
            vec_y = []

            for x, target in zip(vec_sets, vec_func):
                real_output, vec_fi, out_raw = neuron.calculate(x)
                vec_y.append(real_output)

                delta = target - real_output
                if delta != 0:
                    epoch_errors += 1
                    neuron.correct_weights(learning_rate, delta, vec_fi)

            vec_error.append(epoch_errors)
            table.add_row([epoch, [float(w) for w in neuron.weights], vec_y, epoch_errors])

            if epoch_errors == 0:
                break

        print("\nРезультаты обучения на полном наборе:")
        print(table)
        return neuron.weights, vec_error

    else:
        for number_sets in range(2, len(vec_sets)):
            for setX_idx in itertools.combinations(range(len(vec_sets)), number_sets):
                setX = [vec_sets[i] for i in setX_idx]
                setF = [vec_func[i] for i in setX_idx]

                neuron.reset()
                vec_error.clear()
                table = PrettyTable(['K', 'W', 'Y', 'E'])

                for epoch in range(100):
                    vec_y = get_real_function(neuron.weights, setX, vec_centers, func)
                    error = hamming_distance(setF, vec_y)
                    table.add_row([epoch, [float(w) for w in neuron.weights], vec_y, error])
                    vec_error.append(error)

                    if error == 0:
                        break

                    for x, target in zip(setX, setF):
                        real_output, vec_fi, out_raw = neuron.calculate(x)
                        delta = target - real_output
                        if delta != 0:
                            neuron.correct_weights(learning_rate, delta, vec_fi)

                vec_y_all = get_real_function(neuron.weights, vec_sets, vec_centers, func)
                if hamming_distance(vec_func, vec_y_all) == 0:
                    print(f"\nУдалось обучить на {number_sets} наборах:")
                    for i in setX_idx:
                        print(f"X = {vec_sets[i]}", end=' ')
                    print("\n" + str(table))
                    return neuron.weights, vec_error

        print("\nНе удалось найти минимальный набор, на котором сеть обучается без ошибок.")
        return neuron.weights, vec_error


if __name__ == "__main__":
    number_variables = 4
    learning_rate = 0.3

    tt = TruthTable(number_variables)
    sets_x, target_function, centers_rbf_neurons = tt.init_parameters()

    print("Центры RBF:", centers_rbf_neurons)
    print("Целевая функция:", target_function)

    while True:
        fa_type = input("Выберите функцию активации (1 - пороговая, 4 - tanh): ")
        if fa_type in ['1', '4']:
            break
        print("Ошибка! Введите 1 или 4")

    activation_func = ActivationFunction(fa_type)

    print("\n=== ОБУЧЕНИЕ НА ПОЛНОМ НАБОРЕ ===")
    full_weights, full_errors = learning(
        target_function,
        centers_rbf_neurons,
        sets_x,
        activation_func,
        learning_rate=learning_rate,
        full_set=True
    )

    print("\n=== ПОИСК МИНИМАЛЬНОГО НАБОРА И ОБУЧЕНИЕ ===")
    min_weights, min_errors = learning(
        target_function,
        centers_rbf_neurons,
        sets_x,
        activation_func,
        learning_rate=learning_rate,
        full_set=False
    )

    print("\n=== РЕЗУЛЬТАТЫ ===")
    print("Полный набор:")
    print("Веса:", [float(w) for w in full_weights])
    print("Целевая функция:", target_function)
    print("Реальная функция:", get_real_function(full_weights, sets_x, centers_rbf_neurons, activation_func))

    print("\nМинимальный набор:")
    print("Веса:", [float(w) for w in min_weights])
    print("Целевая функция:", target_function)
    print("Реальная функция:", get_real_function(min_weights, sets_x, centers_rbf_neurons, activation_func))

    line_plot(range(len(full_errors)), full_errors, "Epoch", "Errors", "Ошибки (полный набор)")
    if len(min_errors) > 0:
        line_plot(range(len(min_errors)), min_errors, "Epoch", "Errors", "Ошибки (минимальный набор)")
