import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        z = z-np.max(z)
        # Hint: subtract max(z) for numerical stability before computing exp
        z_exp = np.exp(z)
        sum_exp = np.sum(z_exp)
        softmax = z_exp/sum_exp
        # return np.round(your_answer, 4)
        return np.round(softmax,4)
        
