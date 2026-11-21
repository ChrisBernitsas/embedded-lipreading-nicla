"""One inference job at a time, without blocking camera capture."""
from concurrent.futures import ThreadPoolExecutor


class PredictionWorker:
    def __init__(self, predict):
        self.predict = predict
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.generation = None

    def submit(self, sample, generation):
        if self.future is not None:return False
        self.generation = generation
        self.future = self.executor.submit(self.predict, sample.copy())
        return True

    def poll(self, generation):
        if self.future is None or not self.future.done():return None
        future, job_generation = self.future, self.generation
        self.future = None
        result = future.result()
        return result if generation == job_generation else None

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
