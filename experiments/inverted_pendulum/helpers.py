import matplotlib.pyplot as plt
import numpy as np
from veery.viz import use_paper_style

use_paper_style()


def clamp(number, min, max):
    if number < min:
        return min
    elif number > max:
        return max
    else:
        return number
