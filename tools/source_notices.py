# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Keep the PS5_Lichii credits attached to the reviewed distribution inputs."""
from hashlib import sha256
from pathlib import Path

LEDGER = "LICENSES/Lichii-history.txt"
LEDGER_HASH = "548391188e48d1a3e3c4f3eefe4c91b80f2a2ddcba5add3c7cb0486580797dd3"
# Sorted path, NUL and file digest after the recompiler patch and before restoring notices.
INPUT_HASH = "a599b8874e66f963d9afa394c40a1ea9b7af818c51cc40ac9cf89438a3ac242a"
SHADER = "gpu/shaders/astc_decoder.comp"
# These drivers and legacy RPC interfaces are outside the PS5 build.
OMIT = ("sources/PS5_Mesa/src/amd/vpelib/",
        "sources/PS5_Mesa/src/amd/gmlib/",
        "sources/PS5_Mesa/src/amd/lanczoslib/",
        "sources/PS5_PayloadSDK/include/freebsd/rpcsvc/")
UAPI = "sources/PS5_Mesa/include/drm-uapi/"
UAPI_FILES = {"README", "drm.h", "drm_mode.h", "drm_fourcc.h"}
# The pinned SDK already supplies identical copies. Keep the headers used
# by the build and the targets of the SDK's include links in our archive.
FREEBSD = "sources/PS5_PayloadSDK/include/freebsd/"
BASE_SDK_ONLY = frozenset(FREEBSD + name for name in """
    cam/scsi/scsi_ch.h camlib.h dev/an/if_aironet_ieee.h dev/an/if_anreg.h
    dev/bktr/ioctl_meteor.h dev/firewire/firewire.h dev/firewire/firewire_phy.h
    dev/firewire/firewirereg.h dev/firewire/fwdma.h dev/firewire/fwmem.h
    dev/firewire/fwohcireg.h dev/firewire/fwohcivar.h dev/firewire/fwphyreg.h
    dev/firewire/iec13213.h dev/firewire/iec68113.h dev/firewire/if_fwevar.h
    dev/firewire/if_fwipvar.h dev/firewire/sbp.h dev/ic/i82586.h dev/ic/sab82532.h
    dev/ofw/openfirm.h dev/wi/if_wavelan_ieee.h dev/wi/if_wireg.h dev/wi/if_wivar.h
    fmtutils.h fs/msdosfs/denode.h fs/msdosfs/direntry.h fs/msdosfs/fat.h
    fs/msdosfs/msdosfsmount.h fs/nandfs/nandfs_mount.h link.h machine/ieeefp.h
    machine/varargs.h machine/vmparam.h net/altq/altq_cbq.h net/altq/altq_classq.h
    net/altq/altq_rmclass.h net/altq/altq_rmclass_debug.h net/bridgestp.h net/fddi.h
    net/if_atm.h net/if_bridgevar.h net/if_media.h netinet/if_atm.h netnatm/natm.h pcap-bpf.h
    pcap-namedb.h pcap.h pcap/can_socketcan.h pcap/compiler-tests.h pcap/funcattrs.h
    pcap/ipnet.h pcap/namedb.h pcap/pcap.h pcap/sll.h pcap/socket.h pcap/vlan.h ripemd.h
    sha.h sys/bus_dma.h sys/chio.h sys/kernel.h sys/link_aout.h sys/link_elf.h sys/pioctl.h
    sys/posix4.h sys/priority.h sys/rtprio.h sys/shm.h sys/tiio.h sys/timers.h timers.h
    x86/bus.h
    """.split())


def excluded(path):
    return (path in BASE_SDK_ONLY or path.startswith(OMIT) or
            (path.startswith(UAPI) and path[len(UAPI):] not in UAPI_FILES))


def credits(data):
    if sha256(data).hexdigest() != LEDGER_HASH:
        raise ValueError(f"Review attribution changes in {LEDGER}")
    result = {}
    line = None
    for entry in data.splitlines():
        if entry.startswith((b"// SPDX-FileCopyrightText:", b"# SPDX-FileCopyrightText:")):
            line = entry
        elif line and entry.startswith(b"    "):
            path = entry.strip().decode()
            if path in result or (path != SHADER and not path.startswith("sources/PS5_Lichii/src/")):
                raise ValueError(f"Invalid credit path {path}")
            result[path] = line
    if len(result) != 197 or SHADER not in result:
        raise ValueError("Incomplete attribution list")
    return result


def notice_block(line):
    prefix = line.split(b" ", 1)[0] + b" "
    marker = prefix + b"SPDX-License-Identifier: GPL-2.0-or-later\n"
    edit = prefix + b"Mariachii (2026-12-20) restored the original copyright notice.\n"
    return marker, edit + line + b"\n" + marker


def restore(path, data, line):
    marker, block = notice_block(line)
    if (not isinstance(data, bytes) or data.count(marker) != 1 or marker not in data[:1024]
            or b"yuzu Emulator Project" in data):
        raise ValueError(f"Review changed upstream header in {path}")
    return data.replace(marker, block, 1)


class SourceNotices:
    def __init__(self):
        self.lines = credits((Path(__file__).resolve().parents[1] / LEDGER).read_bytes())
        self.inputs = {}

    def check(self, path, data):
        if excluded(path):
            raise ValueError(f"Excluded source in distribution at {path}")
        if path == LEDGER:
            credits(data)
        if path not in self.lines:
            return
        line = self.lines[path]
        marker, block = notice_block(line)
        expected = line + b"\n" + marker if path == SHADER else block
        if (not isinstance(data, bytes) or expected not in data[:1024] or
                data.count(line + b"\n") != 1 or data.count(marker) != 1):
            raise ValueError(f"Missing or duplicate source credit in {path}")
        if path != SHADER:
            self.inputs[path] = sha256(data.replace(block, marker, 1)).digest()

    def finish(self, paths):
        missing = (self.lines.keys() | {LEDGER}) - paths
        if missing:
            raise ValueError(f"Missing credited file {min(missing)}")
        h = sha256()
        for path, digest in sorted(self.inputs.items()):
            h.update(path.encode() + b"\0" + digest)
        if h.hexdigest() != INPUT_HASH:
            raise ValueError("Review the changed PS5_Lichii source and notices")


def check_source_tree(root):
    notices = SourceNotices()
    for entry in (*OMIT, *sorted(BASE_SDK_ONLY)):
        if (root / entry).exists() or (root / entry).is_symlink():
            raise ValueError(f"Excluded source in distribution at {entry}")
    for entry in (root / UAPI).iterdir():
        if entry.is_symlink() or not entry.is_file() or entry.name not in UAPI_FILES:
            raise ValueError(f"Excluded source in distribution at {UAPI}{entry.name}")
    paths = notices.lines.keys() | {LEDGER}
    for path in paths:
        file = root / path
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Missing credited file {path}")
        notices.check(path, file.read_bytes())
    notices.finish(paths)
