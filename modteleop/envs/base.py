import time


class RobotEnv:
    def __init__(self, rate):
        self.rate_last = time.time()
        self.rate = rate

    def rate_sleep(self):
        while self.rate_last + 1.0 / self.rate > time.time():
            time.sleep(0.0001)
        self.rate_last = time.time()
