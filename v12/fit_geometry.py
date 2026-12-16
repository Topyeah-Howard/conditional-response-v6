"""V11 projection targets for evaluation only."""

import numpy as np


def targets(tags):
    result = []
    for label in [3, 4]:
        yy, xx = np.where(tags == label)
        if len(xx) < 6:
            result.append([0, 0, 0, 0, 0])
        else:
            result.append(
                [xx.mean() + 0.5, yy.mean() + 0.5, np.ptp(xx) + 1, np.ptp(yy) + 1, 1]
            )
    return np.array(result)
