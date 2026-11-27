"""Fresh HIP device qualification and Windows local video memory sampling."""
import ctypes as c
from ctypes import wintypes as w
import uuid

MIB = 1024 * 1024
ADAPTER = "AMD Radeon RX 9070 XT"
ARCH = "gfx1201"
CEILING = 13500

class VideoMemoryError(RuntimeError):
    pass


def hip_identity(torch, ordinal):
    p = torch.cuda.get_device_properties(ordinal)
    return {"name": torch.cuda.get_device_name(ordinal), "arch": getattr(p, "gcnArchName", "").split(":")[0],
            "pci": [p.pci_domain_id, p.pci_bus_id, p.pci_device_id], "vram": p.total_memory // MIB}


def discover(torch):
    if not torch.version.hip:
        raise RuntimeError("A Windows ROCm Torch build is required.")
    found = [(i, hip_identity(torch, i)) for i in range(torch.cuda.device_count())]
    matches = [(i, info) for i, info in found if info["name"] == ADAPTER and info["arch"] == ARCH]
    if len(matches) != 1:
        raise RuntimeError("Exactly one RX 9070 XT gfx1201 is required.")
    i, info = matches[0]
    return {"ordinal": i, "identity": info}


def assert_isolated(torch, identity):
    if not torch.version.hip or torch.cuda.device_count() != 1 or hip_identity(torch, 0) != identity:
        raise RuntimeError("The isolated ROCm adapter differs from the discovery result.")
    value = torch.full((256, 256), .125, device="cuda:0", dtype=torch.float16)
    result = value @ value
    if not torch.all(result == 4).item():
        raise RuntimeError("The ROCm FP16 numerical canary failed.")
    torch.cuda.synchronize()
    del result, value
    torch.cuda.empty_cache()


class AdapterDescription(c.Structure):
    _fields_ = [("description", w.WCHAR * 128), ("vendor", w.UINT), ("device", w.UINT),
                ("subsystem", w.UINT), ("revision", w.UINT), ("dedicated", c.c_size_t),
                ("system", c.c_size_t), ("shared", c.c_size_t), ("luid_low", w.DWORD),
                ("luid_high", w.LONG), ("flags", w.UINT)]


class MemoryInfo(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("budget", "usage", "available", "reservation")]


class CounterValue(c.Structure):
    _fields_ = [("status", w.DWORD), ("value", c.c_double)]

class OpenAdapter(c.Structure):
    _fields_ = [("luid_low", w.DWORD), ("luid_high", w.LONG), ("handle", w.UINT)]


class AdapterQuery(c.Structure):
    _fields_ = [("handle", w.UINT), ("kind", w.UINT), ("data", c.c_void_p), ("size", w.UINT)]


def adapter_address(desc):
    gdi = c.WinDLL("gdi32")
    adapter = OpenAdapter(desc.luid_low, desc.luid_high, 0)
    if gdi.D3DKMTOpenAdapterFromLuid(c.byref(adapter)):
        return None
    try:
        address = (w.UINT * 3)()
        query = AdapterQuery(adapter.handle, 6, c.addressof(address), c.sizeof(address))
        if gdi.D3DKMTQueryAdapterInfo(c.byref(query)) == 0:
            return tuple(address)
        return None
    finally:
        gdi.D3DKMTCloseAdapter(c.byref(w.UINT(adapter.handle)))


def com(pointer, method, result, *types):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *types)(table[method])


def guid(value):
    return (c.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def require(status):
    if status:
        raise RuntimeError(f"Windows video memory query failed (0x{status & 0xffffffff:08x}).")


class VideoMemory:
    def __init__(self, pci):
        self.adapter = c.c_void_p()
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        self.pdh = c.WinDLL("pdh")
        factory = c.c_void_p()
        create = c.WinDLL("dxgi").CreateDXGIFactory1
        require(create(c.byref(guid("770aae78-f26f-4dba-a829-253c83d1b387")), c.byref(factory)))
        try:
            enumerate_adapter = com(factory, 12, c.c_long, w.UINT, c.POINTER(c.c_void_p))
            for index in range(32):
                adapter = c.c_void_p()
                status = enumerate_adapter(factory, index, c.byref(adapter))
                if status & 0xffffffff == 0x887A0002:
                    break
                require(status)
                try:
                    desc = AdapterDescription()
                    require(com(adapter, 10, c.c_long, c.POINTER(AdapterDescription))(adapter, c.byref(desc)))
                    if desc.vendor != 0x1002 or desc.description != ADAPTER or adapter_address(desc) != tuple(pci):
                        continue
                    if self.adapter:
                        raise RuntimeError("DXGI exposes more than one matching discrete GPU.")
                    query_interface = com(adapter, 0, c.c_long, c.c_void_p, c.POINTER(c.c_void_p))
                    require(query_interface(adapter, c.byref(guid("645967a4-1392-4310-a798-8053ce3e93fd")),
                                            c.byref(self.adapter)))
                    self.luid = f"luid_0x{desc.luid_high & 0xffffffff:08x}_0x{desc.luid_low:08x}_phys_0"
                finally:
                    com(adapter, 2, w.ULONG)(adapter)
            if not self.adapter:
                raise RuntimeError("The ROCm adapter has no matching AMD DXGI description.")
            require(self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)))
            path = f"\\GPU Adapter Memory({self.luid})\\Dedicated Usage"
            require(self.pdh.PdhAddEnglishCounterW(self.query, c.c_wchar_p(path), 0, c.byref(self.counter)))
        except BaseException:
            self.close()
            raise
        finally:
            com(factory, 2, w.ULONG)(factory)

    def sample(self):
        info, counter = MemoryInfo(), CounterValue()
        function = com(self.adapter, 14, c.c_long, w.UINT, c.c_int, c.POINTER(MemoryInfo))
        require(function(self.adapter, 0, 0, c.byref(info)))
        require(self.pdh.PdhCollectQueryData(self.query))
        require(self.pdh.PdhGetFormattedCounterValue(self.counter, 0x200, None, c.byref(counter)))
        if counter.status not in (0, 1) or counter.value < 0:
            raise RuntimeError("The adapter-wide dedicated memory counter is unavailable.")
        return int(counter.value / MIB), info.usage // MIB, (int(info.budget) - int(info.usage)) // MIB

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = c.c_void_p()
        if self.adapter:
            com(self.adapter, 2, w.ULONG)(self.adapter)
            self.adapter = c.c_void_p()
