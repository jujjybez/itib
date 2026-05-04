import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable


def line_plot(x_data, y_data, x_label="", y_label="", title=""):
    _, ax = plt.subplots()
    ax.plot(x_data, y_data, lw=2, marker='o', color='#539caf', alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    plt.grid()
    plt.show()


class ActivationFunction:
    def __init__(self, type_fa: str):
        self.type = type_fa
        self.net = 0

    def get_value(self, net: float):
        self.net = net
        if self.type == '1':
            return 1 if net >= 0 else 0
        elif self.type == '4':
            return 0.5 * (np.tanh(net) + 1)

    def get_derivative(self):
        if self.type == '1':
            return 1
        elif self.type == '4':
            return 1 / (2 * (np.cosh(self.net) ** 2))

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
        return out_bin, vec_fi, out_raw

    def correct_weights(self, learning_rate: float, delta: float, vec_fi: list):
        for j in range(len(self.weights)):
            self.weights[j] += learning_rate * delta * vec_fi[j]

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
        out_bin = 1 if out_raw >= 0.5 else 0 if func.type == '4' else out_raw
        vec_y.append(int(out_bin))
    return vec_y


def learning(vec_func, vec_sets, vec_centers, func: ActivationFunction, learning_rate=0.3, max_epochs=100):
    vec_error = []
    neuron = RBFNeuron(len(vec_centers), vec_centers, func)
    table = PrettyTable(['K', 'W', 'Y', 'E'])

    for epoch in range(max_epochs):
        epoch_errors = 0
        vec_y = []

        for x, target in zip(vec_sets, vec_func):
            y_bin, vec_fi, out_raw = neuron.calculate(x)
            vec_y.append(y_bin)

            delta = target - out_raw
            if y_bin != target:
                epoch_errors += 1
                neuron.correct_weights(learning_rate, delta, vec_fi)

        vec_error.append(epoch_errors)
        table.add_row([epoch, [float(w) for w in neuron.weights], vec_y, epoch_errors])

        if epoch_errors == 0:
            break

    print("\nРезультаты обучения:")
    print(table)
    return neuron.weights, vec_error


if __name__ == "__main__":
    learning_rate = 0.3

    vec_sets = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 1, 1],
        [1, 1, 1, 0]
    ]

    target_function = [0, 1, 1, 0]

    centers_rbf_neurons = [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0]
    ]

    print("Центры RBF:", centers_rbf_neurons)

    activation_func = ActivationFunction('1')   # 1 - пороговая и 4 - tanh

    full_weights, full_errors = learning(
        target_function,
        vec_sets,
        centers_rbf_neurons,
        activation_func,
        learning_rate=learning_rate,
        max_epochs=100
    )

    print("\n=== РЕЗУЛЬТАТЫ ===")
    print("Веса:", [float(w) for w in full_weights])
    print("Целевая функция:", target_function)
    print("Реальная функция:", get_real_function(full_weights, vec_sets, centers_rbf_neurons, activation_func))

    line_plot(range(len(full_errors)), full_errors, "Epoch", "Errors", "Ошибки обучения")
