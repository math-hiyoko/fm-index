from typing import Literal

import numpy as np
import pytest

from fm_index import MultiFMIndex


@pytest.fixture
def random_data(size: tuple[int, int], ucs: Literal["ucs1", "ucs2", "ucs4"]) -> list[str]:
    rng = np.random.default_rng(42)
    if ucs == "ucs1":
        codepoints = rng.integers(0x20, 0x80, size=size, dtype=np.uint8)
    elif ucs == "ucs2":
        codepoints = rng.integers(0x20, 0xD800, size=size, dtype=np.uint16)
    elif ucs == "ucs4":
        total = size[0] * size[1]
        n1 = total // 2
        n2 = total - n1

        a = rng.integers(0x20, 0xD800, size=n1, dtype=np.uint32)
        b = rng.integers(0xE000, 0x110000, size=n2, dtype=np.uint32)

        flat = np.concatenate([a, b])
        rng.shuffle(flat)
        codepoints = flat.reshape(size)
    else:
        raise ValueError(f"Unknown ucs: {ucs}")
    return ["".join(map(chr, codepoints)) for codepoints in codepoints]


@pytest.fixture
def random_multi_fm_index(
    random_data: list[str], on_disk: bool, array_sampling_rate: int
) -> MultiFMIndex:
    return MultiFMIndex(random_data, on_disk=on_disk, array_sampling_rate=array_sampling_rate)


@pytest.mark.parametrize("on_disk", [False, True], ids=["in_memory", "on_disk"])
@pytest.mark.parametrize(
    "array_sampling_rate", [1, 16, 64], ids=lambda rate: f"sampling_rate_{rate}"
)
@pytest.mark.parametrize("size", [(100, 100), (1000, 100), (100, 1000)])
@pytest.mark.parametrize("ucs", ["ucs1", "ucs2", "ucs4"])
class BenchMultiFMIndex:
    def bench_multi_construction(self, benchmark, random_data, on_disk, array_sampling_rate):
        benchmark(
            MultiFMIndex, random_data, on_disk=on_disk, array_sampling_rate=array_sampling_rate
        )

    def bench_multi_item(self, benchmark, random_multi_fm_index):
        benchmark(random_multi_fm_index.item)

    def bench_multi_contains(self, benchmark, random_multi_fm_index, random_data):
        benchmark(random_multi_fm_index.contains, random_data[0])

    def bench_multi_count_all(self, benchmark, random_multi_fm_index, random_data):
        pattern = random_data[0][:5]
        benchmark(random_multi_fm_index.count_all, pattern)

    def bench_multi_count(self, benchmark, random_multi_fm_index, random_data):
        pattern = random_data[0][:5]
        benchmark(random_multi_fm_index.count, pattern)

    def bench_multi_topk(self, benchmark, random_multi_fm_index, random_data):
        pattern = random_data[0][:5]
        benchmark(random_multi_fm_index.topk, pattern, k=10)

    def bench_multi_locate(self, benchmark, random_multi_fm_index, random_data):
        pattern = random_data[0][:5]
        benchmark(random_multi_fm_index.locate, pattern)

    def bench_multi_iter_locate(self, benchmark, random_multi_fm_index, random_data):
        pattern = random_data[0][:5]
        benchmark(random_multi_fm_index.iter_locate, pattern)

    def bench_multi_startswith(self, benchmark, random_multi_fm_index, random_data):
        prefix = random_data[0][:50]
        benchmark(random_multi_fm_index.startswith, prefix)

    def bench_multi_endswith(self, benchmark, random_multi_fm_index, random_data):
        suffix = random_data[0][-50:]
        benchmark(random_multi_fm_index.endswith, suffix)
