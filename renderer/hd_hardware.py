"""Fresh HIP device qualification and Windows local video memory sampling."""
import ctypes as c
from ctypes import wintypes as w
import json
import re
import sys
import uuid

MIB = 1024 * 1024
ADAPTER = "AMD Radeon RX 9070 XT"
ARCH = "gfx1201"
CEILING = 13500
HIP_ABI = "7.15.26333"
ROCM_ABI = "10.0.0"

class VideoMemoryError(RuntimeError):
    pass


def read_native_abi(root):
    with (root / "workstation-abi.json").open("rb") as source:
        data = source.read(4097)
    if len(data) > 4096:
        raise ValueError("The workstation compatibility profile is oversized.")
    profile = json.loads(data)
    if (not isinstance(profile, dict) or profile != {
            "schema": 1, "windows_build": 26300, "driver": profile.get("driver"),
            "python": "3.12.10", "architecture": ARCH, "hip": HIP_ABI, "rocm": ROCM_ABI}
            or not isinstance(profile["driver"], str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", profile["driver"])):
        raise ValueError("The workstation compatibility profile is invalid.")
    return profile


def assert_native_abi(root):
    import winreg

    profile = read_native_abi(root)
    if (sys.getwindowsversion().build != profile["windows_build"]
            or ".".join(map(str, sys.version_info[:3])) != profile["python"] or c.sizeof(c.c_void_p) != 8):
        raise RuntimeError("The local Windows or Python build is outside the signed compatibility profile.")
    adapters = set()
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        for index in range(winreg.QueryInfoKey(key)[0]):
            name = winreg.EnumKey(key, index)
            if not re.fullmatch(r"[0-9]{4}", name):
                continue
            with winreg.OpenKey(key, name) as entry:
                try:
                    if winreg.QueryValueEx(entry, "DriverDesc")[0] == ADAPTER:
                        adapters.add(winreg.QueryValueEx(entry, "DriverVersion")[0])
                except FileNotFoundError:
                    continue
    if adapters != {profile["driver"]}:
        raise RuntimeError("The discrete GPU driver is outside the signed compatibility profile.")


def hip_identity(torch, ordinal):
    p = torch.cuda.get_device_properties(ordinal)
    return {"name": torch.cuda.get_device_name(ordinal), "arch": getattr(p, "gcnArchName", "").split(":")[0],
            "pci": [p.pci_domain_id, p.pci_bus_id, p.pci_device_id], "vram": p.total_memory // MIB}


def matching_runtime(torch):
    return torch.version.hip == HIP_ABI and getattr(torch.version, "rocm", None) == ROCM_ABI


def discover(torch):
    if not matching_runtime(torch):
        raise RuntimeError("A Windows ROCm Torch build is required.")
    found = [(i, hip_identity(torch, i)) for i in range(torch.cuda.device_count())]
    matches = [(i, info) for i, info in found if info["name"] == ADAPTER and info["arch"] == ARCH]
    if len(matches) != 1:
        raise RuntimeError("Exactly one RX 9070 XT gfx1201 is required.")
    i, info = matches[0]
    return {"ordinal": i, "identity": info}


def assert_isolated(torch, identity):
    if (not matching_runtime(torch) or torch.cuda.device_count() != 1
            or hip_identity(torch, 0) != identity or identity.get("name") != ADAPTER or identity.get("arch") != ARCH):
        raise RuntimeError("The isolated ROCm adapter differs from the discovery result.")
    value = torch.full((256, 256), .125, device="cuda:0", dtype=torch.float16)
    result = value @ value
    if not torch.all(result == 4).item():
        raise RuntimeError("The ROCm FP16 numerical canary failed.")
    torch.cuda.synchronize()
    del result, value
    torch._C._cuda_clearCublasWorkspaces()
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
