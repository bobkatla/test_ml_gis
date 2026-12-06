
import matplotlib.pyplot as plt
import numpy as np


def plot_results(model, X_test, y_test):

    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    # Plot 1: regression fit
    x_line = np.linspace(10, 50, 200).reshape(-1, 1)

    plt.figure()
    plt.scatter(X_test[:, 0], y_test, alpha=0.5)
    plt.plot(x_line[:, 0], model.predict(x_line))
    plt.xlabel("Flow rate")
    plt.ylabel("Fill time")
    plt.title("Linear regression fit")

    # Plot 2: actual versus predicted
    plt.figure()
    plt.scatter(y_test, y_pred, alpha=0.5)

    lower = min(y_test.min(), y_pred.min())
    upper = max(y_test.max(), y_pred.max())

    plt.plot([lower, upper], [lower, upper], "--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual versus predicted")

    # Plot 3: residual distribution
    plt.figure()
    plt.scatter(X_test[:, 0], residuals, alpha=0.5)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Flow rate")
    plt.ylabel("Residual")
    plt.title("Residual plot")

    plt.show()
