import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable


def line_plot(x_data, y_data, x_label="", y_label="", title=""):
    _, ax = plt.subplots()
    ax.plot(x_data, y_data, lw=2, marker='o', color='#134caf', alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    plt.grid()
    plt.show()


class ActivationFunction:
    def __init__(self):
        self.net = 0

    def get_value(self, net: float):
        return (1 - np.exp(-net)) / (1 + np.exp(-net))

    def get_derivative(self, net: float):
        f_net = (1 - np.exp(-net)) / (1 + np.exp(-net))
        return 0.5 * (1 - f_net ** 2)


class Neuron:
    def __init__(self, number_inputs: int, func: ActivationFunction):
        self.weights = np.random.uniform(-0.5, 0.5, number_inputs + 1)
        self.function = func
        self.output = 0
        self.net = 0

    def calculate(self, inputs: list):
        self.net = np.dot(self.weights, inputs)
        self.output = self.function.get_value(self.net)

    def correct_weights(self, learning_rate: float, inputs: list, delta: float):
        self.weights += learning_rate * delta * np.array(inputs)


def get_error(vec_t, vec_y):
    return np.sqrt(np.sum((np.array(vec_t) - np.array(vec_y)) ** 2))


def forward_pass(hidden_neurons, output_neurons, vec_x):
    inputs_hidden = vec_x

    hidden_outputs = [1.0]
    net_hidden = []
    for neuron in hidden_neurons:
        neuron.calculate(inputs_hidden)
        net_hidden.append(neuron.net)
        hidden_outputs.append(neuron.output)

    vec_y = []
    net_outputs = []
    for neuron in output_neurons:
        neuron.calculate(hidden_outputs)
        vec_y.append(neuron.output)
        net_outputs.append(neuron.net)

    return vec_y, net_hidden, net_outputs


def calculate_deltas(architecture, vec_t, vec_y, net_hidden, net_outputs, func, output_neurons):
    J, M = architecture[1], architecture[2]

    # Дельты выходного слоя δ_m^(2)
    delta_m = []
    for m in range(M):
        delta = func.get_derivative(net_outputs[m]) * (vec_t[m] - vec_y[m])
        delta_m.append(delta)

    # Дельты скрытого слоя δ_j^(1)
    delta_j = []
    for j in range(J):
        sum_weighted_deltas = sum(output_neurons[m].weights[j + 1] * delta_m[m] for m in range(M))
        delta = func.get_derivative(net_hidden[j]) * sum_weighted_deltas
        delta_j.append(delta)

    return delta_j, delta_m


def learning(architecture, vec_x, vec_t, learning_rate, func, epsilon):
    N, J, M = architecture  # 2-1-2

    table = PrettyTable(['Эпоха k', 'w_ij^(1)(k)', 'w_jm^(2)(k)', 'y^(k)', 'E(k)'])

    # Инициализация нейронов
    hidden_neurons = [Neuron(N, func) for _ in range(J)]  # N=2 → 3 веса
    output_neurons = [Neuron(J, func) for _ in range(M)]  # J=1 → 2 веса

    epoch = 0
    vec_error = []

    while True:
        # Прямой проход
        vec_y, net_hidden, net_outputs = forward_pass(hidden_neurons, output_neurons, vec_x)
        error = get_error(vec_t, vec_y)
        vec_error.append(error)

        # Таблица
        hidden_weights = [[f"{w:.3f}" for w in neuron.weights] for neuron in hidden_neurons]
        output_weights = [[f"{w:.3f}" for w in neuron.weights] for neuron in output_neurons]
        table.add_row([epoch, hidden_weights, output_weights, [f"{y:.3f}" for y in vec_y], f"{error:.6f}"])

        if error < epsilon:
            break

        # Обратное распространение
        delta_j, delta_m = calculate_deltas(architecture, vec_t, vec_y,
                                            net_hidden, net_outputs, func, output_neurons)

        # Коррекция весов
        inputs_hidden = vec_x  # [1,2,2]
        for j, neuron in enumerate(hidden_neurons):
            neuron.correct_weights(learning_rate, inputs_hidden, delta_j[j])

        hidden_outputs = [1.0] + [hidden_neurons[0].output]
        for m, neuron in enumerate(output_neurons):
            neuron.correct_weights(learning_rate, hidden_outputs, delta_m[m])

        epoch += 1

    print(table)
    return vec_y, vec_error


if __name__ == "__main__":
    # Параметры задачи
    architecture = [2, 1, 2]
    vec_x = [1, 2, 2]
    vec_t = [0.3, 0.1]
    learning_rate = 1.0
    epsilon = 0.001

    fa = ActivationFunction()
    final_y, errors = learning(architecture, vec_x, vec_t, learning_rate, fa, epsilon)

    print(f"\nФинальный выход: y = {final_y}")
    print(f"Целевой выход: t = {vec_t}")

    # График ошибки
    line_plot(list(range(len(errors))), errors, "Эпоха k", "Ошибка E(k)", "Зависимость ошибки от эпохи")
