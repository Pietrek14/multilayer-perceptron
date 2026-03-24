from typing import Callable, Self
import numpy as np
from math import e

from random import random

from activation_func import ActivationFunction, Sigmoid

class Layer:
    def __init__(self, input_count: int, output_count: int, activation_func: ActivationFunction):
        self.__weights = np.matrix([[random() for _ in range(input_count)] for _ in range(output_count)])
        self.__biases = np.array([random() for _ in range(output_count)])
        self.__input_count = input_count
        self.__output_count = output_count
        self.__activation_func = activation_func

    def feed_forward(self, input: np.ndarray) -> np.ndarray:
        # if len(input) != self.__input_count:
        #     raise ValueError(f"Layer expected an {self.__input_count}-element input, got {len(input)} elements instead")

        sum = (self.__weights.dot(input).T + self.__biases).T
        activations = self.__activation_func(sum)

        return activations

class NeuralNetwork:
    def __init__(self, layer_sizes: list[int], activation_func: ActivationFunction):
        self.__layers = []

        for input_count, output_count in zip(layer_sizes, layer_sizes[1:]):
            self.__layers.append(Layer(input_count, output_count, activation_func))

    def run(self, input: np.ndarray) -> np.ndarray:
        value = input

        for layer in self.__layers:
            value = layer.feed_forward(value)

        return value

def main():
    network = NeuralNetwork([4, 2, 2, 1], Sigmoid)

    start = np.array([[0.5, 0.5, 0.5, 0.5]]).T

    print(start)

    print(network.run(start))

if __name__ == "__main__":
    main()