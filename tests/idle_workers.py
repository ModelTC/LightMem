#!/usr/bin/env python3
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time, sleep

import torch
from light_mem import PyLocalCacheService, PyState


def wait_finished(task, num_blocks):
    deadline = monotonic() + 5
    while not task.ready():
        assert monotonic() < deadline, "Cache workers did not finish the task"
        sleep(0.001)
    assert task.state() == [PyState.Finished] * num_blocks


def assert_idle():
    started = monotonic()
    cpu_started = process_time()
    sleep(0.5)
    cores = (process_time() - cpu_started) / (monotonic() - started)
    print(f"Idle worker CPU: {cores:.4f} logical cores", flush=True)
    assert cores < 0.1, f"Idle cache workers used {cores:.4f} logical cores"


def main():
    os.environ["LIGHTMEM_MAX_BLOCK_SIZE_MB"] = "1"
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        kvcache = torch.full((8, 1 << 20), 53, dtype=torch.uint8)
        service = PyLocalCacheService(kvcache, str(Path(directory) / "cache"), 32 << 20, 1, 24)
        assert service._n == 1
        assert_idle()

        for round_number, num_blocks in enumerate((1, 4)):
            kvcache[:4].fill_(53)
            hashes = list(range(100 + 4 * round_number, 100 + 4 * round_number + num_blocks))
            indices = torch.arange(num_blocks, dtype=torch.int32)
            aborted = service.create([item + 100 for item in hashes], indices + 4, "w")
            service.abort(aborted)
            del aborted
            wait_finished(service.create(hashes, indices, "w"), num_blocks)
            kvcache[:4].zero_()
            wait_finished(service.create(hashes, indices, "r"), num_blocks)
            assert torch.all(kvcache[:num_blocks] == 53)
            assert_idle()

        started = monotonic()
        del service
        elapsed = monotonic() - started
        print(f"Idle service shutdown: {elapsed:.4f} seconds", flush=True)
        assert elapsed < 2


if __name__ == "__main__":
    main()
