from collections import deque
import numpy as np


class MovingAverageQueue:
    def __init__(self, k, n, tau):
        """
        Initialize the queue with a maximum size, array dimension, and smoothing factor.

        Args:
        k (int): The maximum size of the queue.
        n (int): The dimension of the numpy arrays.
        tau (float): The smoothing factor for the moving average (0 < tau <= 1).
        """
        if not (0 < tau <= 1):
            raise ValueError("tau must be between 0 and 1")

        self.k = k
        self.queue = deque(maxlen=k)
        self.dimension = n
        self.tau = tau
        self.moving_average = np.zeros(n)

    def add(self, arr):
        """
        Add a new array to the queue and update the moving average.

        Args:
        arr (np.ndarray): A numpy array of dimension N.

        Returns:
        np.ndarray: The updated moving average.
        """
        if not isinstance(arr, np.ndarray) or arr.shape != (self.dimension,):
            raise ValueError(f"Input must be a numpy array of dimension ({self.dimension},)")

        if len(self.queue) == self.k:
            # Remove the oldest element
            self.queue.popleft()

        # Add the new array to the queue
        self.queue.append(arr)

        # Update the moving average using tau
        self.moving_average = self.tau * self.moving_average + (1 - self.tau) * arr

        return self.get_moving_average()

    def get_moving_average(self):
        """
        Get the current moving average.

        Returns:
        np.ndarray: The moving average of the queue.
        """
        return self.moving_average


# Example usage
if __name__ == "__main__":
    k = 3  # Size of the queue
    n = 4  # Dimension of the numpy arrays
    tau = 0.5  # Smoothing factor
    queue = MovingAverageQueue(k, n, tau)

    data = [
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([2.0, 3.0, 4.0, 5.0]),
        np.array([3.0, 4.0, 5.0, 6.0]),
        np.array([4.0, 5.0, 6.0, 7.0])
    ]

    for arr in data:
        moving_average = queue.add(arr)
        print(f"Added: {arr}, Moving Average: {moving_average}")
