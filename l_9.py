import random
from tkinter import *
from tkinter import messagebox
from math import sqrt


# Метрики расстояний
def manhattan(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def euclidean(p1, p2):
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# Алгоритм K-медиан
class KMedians:
    def __init__(self, k=3, distance_metric='euclidean', max_iterations=100):
        self.k = k
        self.max_iterations = max_iterations
        self.distance_metric = distance_metric
        self.medoids = []
        self.labels = []

    def distance(self, p1, p2):
        if self.distance_metric == 'manhattan':
            return manhattan(p1, p2)
        else:
            return euclidean(p1, p2)

    def fit(self, points):
        # Инициализация: случайный выбор k точек из данных как медоидов
        self.medoids = random.sample(points, self.k)

        for iteration in range(self.max_iterations):
            # 1: Назначение точек к ближайшему медоиду
            clusters = [[] for _ in range(self.k)]
            for point in points:
                distances = [self.distance(point, medoid) for medoid in self.medoids]
                cluster_index = distances.index(min(distances))
                clusters[cluster_index].append(point)

            # 2: Обновление медоидов -> выбор нового медоида как точки, минимизирующей сумму расстояний
            new_medoids = []
            improved = False
            for cluster in clusters:
                if not cluster:
                    new_medoids.append(random.choice(points))
                    continue

                # Для каждого кандидата в кластере вычисляем общую стоимость
                best_medoid = self.medoids[clusters.index(cluster)]
                best_cost = sum(self.distance(p, best_medoid) for p in cluster)

                for candidate in cluster:
                    cost = sum(self.distance(p, candidate) for p in cluster)
                    if cost < best_cost:
                        best_cost = cost
                        best_medoid = candidate
                        improved = True

                new_medoids.append(best_medoid)

            self.medoids = new_medoids

            # Проверка сходимости
            if not improved:
                break

        # Финальное назначение меток
        self.labels = []
        for point in points:
            distances = [self.distance(point, medoid) for medoid in self.medoids]
            self.labels.append(distances.index(min(distances)))

    def get_medoids(self):
        return self.medoids

    def get_labels(self):
        return self.labels


# GUI приложение
class KMediansApp:
    def __init__(self, master):
        self.master = master
        self.master.title("K-Медиан Кластеризация")
        self.master.geometry("700x500")

        self.points = []
        self.distance_metric = StringVar(value='euclidean')
        self.k_value = IntVar(value=3)
        self.step_mode = BooleanVar(value=False)

        self.setup_ui()
        self.canvas.bind("<Button-1>", self.add_point)  # Клик для добавления точки

    def setup_ui(self):
        # Canvas для рисования
        self.canvas = Canvas(self.master, width=600, height=450, bg='white', relief='sunken', bd=2)
        self.canvas.grid(row=0, column=0, columnspan=3, padx=10, pady=10)

        # Инструкция
        Label(self.master, text="Кликните на canvas для добавления точек. Ctrl+клик - очистить.",
              font=('Arial', 9)).grid(row=1, column=0, columnspan=3, sticky='w')

        # Количество кластеров
        Label(self.master, text="K:").grid(row=2, column=0, sticky='e')
        Entry(self.master, textvariable=self.k_value, width=5).grid(row=2, column=1, sticky='w')

        # Метрика расстояния
        Label(self.master, text="Метрика:").grid(row=3, column=0, sticky='e')
        OptionMenu(self.master, self.distance_metric, 'euclidean', 'manhattan').grid(row=3, column=1, sticky='w')

        # Кнопки
        Button(self.master, text="Очистить точки", command=self.clear_points).grid(row=5, column=0, pady=5)
        Button(self.master, text="Кластеризовать", command=self.run_clustering, bg='lightgreen').grid(row=5, column=1,
                                                                                                      pady=5)
        self.kmedians = None
        self.current_iteration = 0
        self.max_iterations = 100

    def add_point(self, event):
        x, y = event.x, event.y
        if 10 <= x <= 590 and 10 <= y <= 440:
            self.points.append([x, y])
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill='black', outline='gray')
            self.canvas.update()

    def clear_points(self):
        self.points = []
        self.canvas.delete("all")

    def run_clustering(self):
        if len(self.points) < self.k_value.get():
            messagebox.showwarning("Ошибка", f"Нужно минимум {self.k_value.get()} точек для K={self.k_value.get()}.")
            return

        self.kmedians = KMedians(
            k=self.k_value.get(),
            distance_metric=self.distance_metric.get(),
            max_iterations=self.max_iterations
        )
        self.current_iteration = 0

        if self.step_mode.get():
            self.step_button = Button(self.master, text="Шаг →", command=self.step_clustering)
            self.step_button.grid(row=5, column=2)
            self.cluster_button.config(state='disabled')
            self.show_step()
        else:
            self.kmedians.fit(self.points)
            self.display_clusters()
            messagebox.showinfo("Готово", "Кластеризация завершена!")

    def step_clustering(self):
        if self.current_iteration == 0:
            # Инициализация
            self.kmedians.medoids = random.sample(self.points, self.kmedians.k)

        if self.current_iteration >= self.kmedians.max_iterations:
            self.labels = self.kmedians.labels  # Финальные метки
            self.display_clusters()
            self.step_button.config(state='disabled')
            self.cluster_button.config(state='normal')
            messagebox.showinfo("Готово", "Кластеризация завершена!")
            return

        # Выполняем итерацию
        clusters = [[] for _ in range(self.kmedians.k)]
        for point in self.points:
            distances = [self.kmedians.distance(point, medoid) for medoid in self.kmedians.medoids]
            cluster_index = distances.index(min(distances))
            clusters[cluster_index].append(point)

        # Обновление медоидов
        new_medoids = []
        for cluster in clusters:
            if not cluster:
                new_medoids.append(random.choice(self.points))
                continue
            best_medoid = self.kmedians.medoids[clusters.index(cluster)]
            best_cost = sum(self.kmedians.distance(p, best_medoid) for p in cluster)
            for candidate in cluster:
                cost = sum(self.kmedians.distance(p, candidate) for p in cluster)
                if cost < best_cost:
                    best_cost = cost
                    best_medoid = candidate
            new_medoids.append(best_medoid)

        self.kmedians.medoids = new_medoids
        self.current_iteration += 1

        self.show_step()

    def show_step(self):
        self.canvas.delete("all")
        # Показываем точки с назначенными кластерами
        temp_labels = []
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
        for i, point in enumerate(self.points):
            distances = [self.kmedians.distance(point, medoid) for medoid in self.kmedians.medoids]
            label = distances.index(min(distances))
            temp_labels.append(label)
            color = colors[label % len(colors)]
            self.canvas.create_oval(point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3, fill=color)

        # Медоиды большими черными кружками
        for medoid in self.kmedians.medoids:
            self.canvas.create_oval(medoid[0] - 6, medoid[1] - 6, medoid[0] + 6, medoid[1] + 6, fill='black',
                                    outline='white', width=2)

        # Инфо об итерации
        info = f"K={self.k_value.get()}, Метрика: {self.distance_metric.get()}"
        self.canvas.create_text(300, 20, text=info, font=('Arial', 10, 'bold'), fill='blue')

    def display_clusters(self):
        self.canvas.delete("all")
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']

        for i, point in enumerate(self.points):
            color = colors[self.kmedians.get_labels()[i] % len(colors)]
            self.canvas.create_oval(point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3, fill=color)

        # Медоиды
        for medoid in self.kmedians.get_medoids():
            self.canvas.create_oval(medoid[0] - 8, medoid[1] - 8, medoid[0] + 8, medoid[1] + 8,
                                    fill='black', outline='white', width=3)

        info = f"K={self.k_value.get()}, Метрика: {self.distance_metric.get()}"
        self.canvas.create_text(300, 20, text=info, font=('Arial', 12, 'bold'), fill='darkblue')


# Запуск
if __name__ == "__main__":
    root = Tk()
    app = KMediansApp(root)
    root.mainloop()
