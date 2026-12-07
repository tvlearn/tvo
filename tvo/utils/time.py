import time

class Timer(object):
    """
    A context manager for measuring the execution time of a code block and storing the result in a dictionary.

    Parameters
    ----------
    dictionary : dict
        A dictionary where the elapsed time will be stored.
    name : str
        The key to use in the dictionary for storing the elapsed time.
    """

    def __init__(self, dictionary, name=""):
        self.dictionary = dictionary
        self.name = name

    def __enter__(self):
        """
        Starts the timer.
        """
        self.start = time.monotonic()

    def __exit__(self, type, value, traceback):
        """
        Stops the timer and stores the elapsed time in the dictionary.
        """
        elapsed = time.monotonic() - self.start
        self.dictionary[self.name] = self.dictionary.get(self.name, 0) + elapsed