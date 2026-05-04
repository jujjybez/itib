import math
import itertools
import matplotlib.pyplot as plot
from typing import Sequence
from abc import ABC, abstractmethod


class Neuron(ABC):
    def __init__(self, initial_weights: Sequence[float], expected_output: Sequence[int], learning_speed: float = 0.2):
        if len(initial_weights) != 5:
            raise ValueError("Неверное количество значений весов")
        self.weights = initial_weights

        if not (0 < learning_speed <= 1):
            raise ValueError("Скорость обучения не попадает в (0, 1]")
        self.learning_speed = learning_speed

        if len(expected_output) != 16:
            raise ValueError("Неверная длина целевого вектора")
        self.expected_output = expected_output

        self.input_packages = list(itertools.product([0, 1], repeat=4))

    @abstractmethod
    def train(self):
        pass

    @abstractmethod
    def activation_function(self, input_values: Sequence[int]) -> int:
        pass

    def get_output(self) -> Sequence[int]:
        return [self.activation_function(package) for package in self.input_packages]

    def compute_error(self, generated_output: Sequence[int]) -> int:
        return sum(i != j for i, j in zip(generated_output, self.expected_output))

    @staticmethod
    def graph(epoch_number: int, error_log: Sequence[int], title: str) -> None:
        plot.title(title)
        plot.xlabel("Номер эпохи")
        plot.ylabel("Суммарная ошибка E")
        plot.grid(True)
        epochs_range = list(range(epoch_number + 1))
        plot.plot(epochs_range, error_log)
        plot.show()

    @staticmethod
    def bin_to_dec(binary_seq: Sequence[int]) -> int:
        return int(''.join(map(str, binary_seq)), 2)


# Целевая БФ: F = (x1 + x2 + x3)(x2 + x3 + x4)
target_values = [0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]


class ThresholdNeuron(Neuron):
    def updated_weights(self, input_package, error):
        self.weights = [wi + self.learning_speed * error * (1 if i == 0 else input_package[i - 1])
                        for i, wi in enumerate(self.weights)]

    def train(self):
        epochs_limit = 100
        error_log = []

        for epoch in range(epochs_limit):
            results = self.get_output()
            error = self.compute_error(results)
            print(f"Эпоха {epoch}: Y = {results}, W = {[round(float(v), 4) for v in self.weights]}, E = {error}")
            error_log.append(error)

            if error == 0:
                self.graph(epoch, error_log, "Пороговая ФА - Все комбинации")
                break

            for idx, package in enumerate(self.input_packages):
                error = self.expected_output[idx] - self.activation_function(package)
                self.updated_weights(package, error)

    def activation_function(self, x_vector) -> int:
        net = sum(wi * xi for wi, xi in zip(self.weights[1:], x_vector)) + self.weights[0]
        return 1 if net >= 0 else 0


class TanhNeuron(Neuron):
    def adjust_weights(self, package, delta, derivative):
        self.weights = [wi + self.learning_speed * delta * derivative * (1 if j == 0 else package[j - 1])
                        for j, wi in enumerate(self.weights)]

    def train(self, dataset=None, verbose=True) -> bool:
        if dataset is None:
            dataset = self.input_packages

        epochs_limit = 100
        error_log = []
        for epoch in range(epochs_limit):
            results = self.get_output()
            error = self.compute_error(results)
            error_log.append(error)
            if verbose:
                print(f"Эпоха {epoch}: Y = {results}, W = {[round(float(v), 3) for v in self.weights]}, E = {error}")

            if error == 0:
                if verbose:
                    self.graph(epoch, error_log, "Tanh ФА - Все комбинации")
                return True

            for package in dataset:
                output = self.activation_function(package)
                delta = self.expected_output[self.bin_to_dec(package)] - output
                derivative = self.tanh_derivative(package)
                self.adjust_weights(package, delta, derivative)

        return False

    def selective_train(self):
        print("Поиск минимального обучающего набора для Tanh ФА:")
        for count in range(2, 16):
            for subset in itertools.combinations(self.input_packages, count):
                self.weights = [0] * 5
                if self.train(list(subset), False):
                    print(f"\nНайден минимальный набор из {count} векторов:")
                    print(f"   Набор: {subset}")
                    self.weights = [0] * 5
                    self.train(list(subset), True)
                    return
        print("Минимальный набор не найден")

    def activation_function(self, x) -> int:
        return 1 if self.tanh_function(x) >= 0.5 else 0

    def tanh_function(self, x) -> float:
        net = sum(wi * xi for wi, xi in zip(self.weights[1:], x)) + self.weights[0]
        return 0.5 * (math.tanh(net) + 1)

    def tanh_derivative(self, x) -> float:
        net = sum(wi * xi for wi, xi in zip(self.weights[1:], x)) + self.weights[0]
        try:
            return 0.5 * (1 / math.cosh(net)) ** 2
        except ZeroDivisionError:
            return 1


print("Модель БФ: F = (x1 + x2 + x3)(x2 + x3 + x4)")
print("Целевые значения:", target_values)
print("\n" + "=" * 80)
print("1. Пороговая функция активации f(net) = 1{if net>=0}, 0{if net<0}")
print("   Обучение на всех 16 комбинациях:")
first_task = ThresholdNeuron([0] * 5, target_values)
first_task.train()

print("\n" + "=" * 80)
print("2. TANH функция активации f(net) = 1/2(tanh(net) + 1)")
print("   Обучение на всех 16 комбинациях:")
second_task = TanhNeuron([0] * 5, target_values)
second_task.train()

print("\n" + "=" * 80)
print("3. TANH функция - обучение на ограниченном наборе")
print("   Поиск минимального обучающего набора данных:")
third_task = TanhNeuron([0] * 5, target_values)
third_task.selective_train()
