"""Report exact process bytes on the same AMD adapter as the ROCm worker."""

import ctypes as c
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from renderer.hd_hardware import CounterValue, VideoMemory, require


def sample(pid):
    adapter = VideoMemory((3, 0, 0))
    query = c.c_void_p()
    pdh = adapter.pdh
    try:
        require(pdh.PdhOpenQueryW(None, 0, c.byref(query)))
        counters = {}
        for kind in ("Dedicated Usage", "Shared Usage"):
            counter = c.c_void_p()
            path = f"\\GPU Process Memory(pid_{pid}_{adapter.luid})\\{kind}"
            require(pdh.PdhAddEnglishCounterW(query, c.c_wchar_p(path), 0, c.byref(counter)))
            counters[kind] = counter
        for _ in sys.stdin:
            require(pdh.PdhCollectQueryData(query))
            result = {"adapter": adapter.luid}
            for kind, counter in counters.items():
                value = CounterValue()
                require(pdh.PdhGetFormattedCounterValue(counter, 0x200, None, c.byref(value)))
                if value.status not in (0, 1) or value.value < 0:
                    raise RuntimeError(f"Invalid GPU {kind} sample.")
                result[kind] = int(value.value)
            print(json.dumps(result), flush=True)
    finally:
        if query:
            pdh.PdhCloseQuery(query)
        adapter.close()


if __name__ == "__main__":
    sample(int(sys.argv[1]))
