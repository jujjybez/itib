import numpy as np
import matplotlib.pyplot as plt


def function(t):
    return np.exp(t - 2) - np.sin(t)


def adjust_weight(learning_speed, error, reference_value):
    return learning_speed * error * reference_value


def output_net(inputs, w):
    return sum(i * w for i, w in zip(inputs, w))


def calculate_error(actual, predicted):
    return np.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)))


def train_function(data, learning_speed, depth, max_iteration, number_samples):
    model_w = [0] * depth
    before_value = [0] * (number_samples * 2)

    for epoch in range(max_iteration):
        for ids in range(depth, number_samples):
            before_value[ids] = output_net(data[ids - depth:ids - 1], model_w)
            error = data[ids] - before_value[ids]
            for j in range(depth):
                model_w[j] += adjust_weight(learning_speed, error, data[ids - depth + j])
    return before_value, model_w


def make_forecast(data, pasts, model_w, depth, number_samples, errors):
    for ids in range(number_samples, number_samples * 2):
        pasts[ids] = output_net(data[ids - depth:ids - 1], model_w)
    errors.append(calculate_error(data, pasts))
    return pasts


def plot_results(x_values, origin, predicted, depth, left, right):
    plt.plot(x_values[:20], origin[:20], 'ko-', label='Исходные данные [-1,2]')
    plt.plot(x_values[20:], origin[20:], 'go--', label='Реальные значения (2,5]')
    plt.plot(x_values[depth:], predicted[depth:], 'ro-', label='Прогноз')
    plt.axvline(x=x_values[19], color='blue', linestyle='--', label='Граница обучения/прогноза')
    plt.axvline(x=left, color='gray', linestyle=':')
    plt.axvline(x=right, color='gray', linestyle=':')
    plt.title("Прогнозирование x(t) = exp(t-2) - sin(t) методом скользящего окна")
    plt.xlabel('t')
    plt.ylabel('x(t)')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_error(error_values, parameters_range, parameters_label):
    plt.plot(parameters_range, error_values, 'bo-')
    plt.title(f"Зависимость СКО от {parameters_label}")
    plt.xlabel(parameters_label)
    plt.ylabel('Среднеквадратичная ошибка E')
    plt.grid(True)
    plt.show()


def execute():
    # Параметры задачи
    a, b = -1, 2
    N = 20  # количество точек обучения
    x_all = np.linspace(a, 2*b - a, N*2)
    y_all = [function(t) for t in x_all]
    y_train = y_all[:N]

    # Исходные параметры
    learning_rate = 0.2
    depth = 4
    max_epochs = 1000

    print("=== Обучение с исходными параметрами ===")
    predicted, weights = train_function(y_train, learning_rate, depth, max_epochs, N)
    make_forecast(y_all, predicted, weights, depth, N, [])
    plot_results(x_all, y_all, predicted, depth, a, b)

    print("\n=== Исследование влияния скорости обучения ===")
    rate_variations = np.linspace(0.1, 1, 10)
    error_rate = []
    for rate in rate_variations:
        predicted, w = train_function(y_train, rate, depth, max_epochs, N)
        make_forecast(y_all, predicted, w, depth, N, error_rate)
    plot_error(error_rate, rate_variations, "скорости обучения η")

    print("\n=== Исследование влияния количества эпох ===")
    epoch_variations = np.arange(300, 3001, 100)
    error_epochs = []
    for epochs in epoch_variations:
        predicted, w = train_function(y_train, learning_rate, depth, epochs, N)
        make_forecast(y_all, predicted, w, depth, N, error_epochs)
    plot_error(error_epochs, epoch_variations, "количества эпох M")

    print("\n=== Исследование влияния размера окна p ===")
    p_variations = range(2, 13)
    error_window = []
    for p in p_variations:
        predicted, w = train_function(y_train, learning_rate, p, max_epochs, N)
        make_forecast(y_all, predicted, w, p, N, error_window)
    plot_error(error_window, p_variations, "размера окна p")

    print("\n=== Прогноз с оптимальными параметрами ===")
    best_rate = rate_variations[np.argmin(error_rate)]
    best_epoch = epoch_variations[np.argmin(error_epochs)]
    best_p = p_variations[np.argmin(error_window)]

    optimal_predicted, optimal_weights = train_function(y_train, best_rate, best_p, int(best_epoch), N)
    error_metrics = []
    make_forecast(y_all, optimal_predicted, optimal_weights, best_p, N, error_metrics)
    plot_results(x_all, y_all, optimal_predicted, best_p, a, b)

    print(f"\n=========================")
    print(f"Скорость обучения η:     {best_rate:.3f}")
    print(f"Количество эпох M:       {int(best_epoch)}")
    print(f"Размер окна p:           {best_p}")
    print(f"Минимальная СКО:         {min(error_rate):.6f}")


if __name__ == "__main__":
    execute()
