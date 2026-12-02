"""Galton (1886): predict a son's height from his parents' heights with Gradient Descent."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

LEARNING_RATE = 0.05
STEPS = 1000
EXAMPLE = pd.DataFrame({"father": [64, 66, 68, 70, 72],
                        "mother": [64, 67, 64, 69, 67],
                        "son":    [68, 67, 67, 70, 71]})


def gradient_descent(x, y):
    means = x.mean(axis=0)
    u = x - means
    a, b = 0.0, np.zeros(x.shape[1])
    losses = []
    for _ in range(STEPS):
        error = y - (a + u @ b)
        losses.append(np.mean(error ** 2))
        a -= LEARNING_RATE * (-2 * error.mean())
        b -= LEARNING_RATE * (-2 * u.T @ error / len(y))
    intercept = a - means @ b
    return intercept, b, losses


def r2(y, prediction):
    return 1 - np.sum((y - prediction) ** 2) / np.sum((y - y.mean()) ** 2)


def predict(x, intercept, b):
    return intercept + x @ b


def cross_val_r2(x, y, folds=5):
    scores = []
    for train, test in KFold(folds, shuffle=True, random_state=42).split(x):
        intercept, b, _ = gradient_descent(x[train], y[train])
        scores.append(r2(y[test], predict(x[test], intercept, b)))
    return np.mean(scores)


def solve_example():
    x, y = EXAMPLE[["father", "mother"]].values, EXAMPLE["son"].values
    intercept, (b_father, b_mother), losses = gradient_descent(x, y)
    print(f"Example (5 families): son = {intercept:.2f} + {b_father:.3f} father + {b_mother:.3f} mother")
    return losses


def compare_models(sons):
    y = sons["childHeight"].values
    scores = {}
    for features in (["father"], ["mother"], ["father", "mother"]):
        x = sons[features].values
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        intercept, b, _ = gradient_descent(x_train, y_train)
        scores[" + ".join(features)] = cross_val_r2(x, y)
        equation = " + ".join(f"{coef:.2f} {name}" for coef, name in zip(b, features))
        print(f"{' + '.join(features):16} R2 test = {r2(y_test, predict(x_test, intercept, b)):.3f}  "
              f"CV R2 = {scores[' + '.join(features)]:.3f}  son = {intercept:.2f} + {equation}")
    return scores


def plot_results(losses, scores):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(losses[:100])
    left.set(title="Example: the loss goes down", xlabel="Step", ylabel="Loss", yscale="log")
    right.bar(scores.keys(), scores.values())
    right.set(title="481 sons: model comparison", ylabel="CV R2")
    plt.tight_layout()
    plt.savefig("results.png")
    plt.show()


def main():
    losses = solve_example()
    data = pd.read_csv("data/galton_families.csv")
    sons = data[data["gender"] == "male"]
    print(f"\nFull data: {len(sons)} sons")
    scores = compare_models(sons)
    plot_results(losses, scores)


if __name__ == "__main__":
    main()
