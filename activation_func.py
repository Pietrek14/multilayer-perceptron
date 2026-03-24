from typing import Any, Callable
import numpy as np

from math import e

class ActivationFunction:
    def __init__(self, func: Callable[[float], float], derivative: Callable[[float], float]):
        self.__func = np.vectorize(func)
        self.__derivative = np.vectorize(derivative)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.__func(x)
    
    """
    Returns the function's derivative as a Callable
    """
    def d(self) -> Callable[[np.ndarray], np.ndarray]:
        return self.__derivative
    
def sigmoid(x: float) -> float:
    return 1 / (1 + e**(-x))

def sigmoid_d(x: float) -> float:
    return sigmoid(x) * (1 - sigmoid(x))

Sigmoid = ActivationFunction(sigmoid, sigmoid_d)
