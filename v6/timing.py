"""Paired latency test of deployed single-seed models, without shared features."""

from train import *
import csv


def run():
    data = [
        r
        for r in json.loads(Path("manifest.json").read_text())
        if r["part"] == "vehicle"
    ]
    nets = {name: Segmenter(name + "_0.npz") for name in GROUPS}
    for net in nets.values():
        for r in data[:3]:
            net(image(r))
    rng = np.random.default_rng(101)
    with open("cost.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "model", "ms", "cpu_ms"])
        for i, r in enumerate(data):
            im = image(r)
            for name in rng.permutation(list(nets)):
                net = nets[name]
                t = time.perf_counter_ns()
                c = time.process_time_ns()
                m = net(im)
                dt = time.perf_counter_ns() - t
                cpu = time.process_time_ns() - c
                w.writerow([r["id"], name, dt / 1e6, cpu / 1e6])
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    run()
