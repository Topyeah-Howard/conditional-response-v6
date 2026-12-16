import numpy as np

from network import fit
from scene import Scene

if __name__ == "__main__":
    histories = [Scene(s).history(18) for s in range(12000, 12048)]
    w, loss = fit(histories)
    np.savez("relation.npz", *w)
    np.savetxt("results/loss.csv", loss, header="training_mse", comments="")
    print(loss[:50].mean(), loss[-50:].mean())
