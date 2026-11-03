"""Verified PYNQ 3.1 overlay loading; no MMIO on metadata alone.

PYNQ 3.1 Overlay(download=False) changes device.bitfile_name while parsing.
Consequently is_loaded() alone may return True even before a download. Verify
the persistent record of a completed download, including the stored hash and
timestamp. Never reconstruct GlobalState to check the stored hash: its model
constructor recomputes that hash from the file currently on disk.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import threading
from .control import Rejected


_state_lock = threading.RLock()
_cached_state_key = None
_cached_state_value = None


def _file_key(path):
    st = path.stat()
    return (str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _state():
    """Stat on every guard; parse only an unchanged, complete file snapshot.

    Reopening JSON and resolving its path for every UART byte introduced
    millisecond gaps into the original protocol. No time-based grace period is
    used: replacement, rewrite, truncation and removal invalidate the next guard.
    """
    global _cached_state_key, _cached_state_value
    from pynq.pl_server.global_state import _get_state_path
    path = Path(_get_state_path())
    with _state_lock:
        try:
            key = _file_key(path)
            if key == _cached_state_key:
                return dict(_cached_state_value)
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict) or _file_key(path) != key:
                raise ValueError('FPGA state changed while reading')
            _cached_state_key, _cached_state_value = key, value
            return dict(value)
        except (OSError, ValueError):
            _cached_state_key, _cached_state_value = None, None
            return {}


@lru_cache(maxsize=32)
def _resolved_identity(filename, timestamp, digest):
    # The cache key includes the complete download token, not just a filename.
    return (str(Path(filename).resolve()) if filename else None, timestamp, digest)


def _identity(state):
    return _resolved_identity(state.get('bitfile_name'), state.get('timestamp'),
                              state.get('bitfile_hash'))


def assert_overlay_current(overlay):
    expected = getattr(overlay, '_robot_download_identity', None)
    if not expected or _identity(_state()) != expected:
        raise Rejected('No verified matching FPGA download, or overlay changed; stop and reload with actuator power off')


def overlay_is_current(overlay):
    try:
        assert_overlay_current(overlay)
        return True
    except Rejected:
        return False


def load_overlay(bitfile, download=False):
    """Attach to a verified existing download, or explicitly download once.

The caller must confirm actuator power is OFF before download=True. This
function never decides to download automatically after an attach failure.
"""
    from pynq import Overlay
    bit = Path(bitfile).resolve()
    digest = hashlib.sha1(bit.read_bytes()).hexdigest()  # PYNQ persistent format
    before = _identity(_state())
    if not download and (before[0] != str(bit) or not before[1] or before[2] != digest):
        raise Rejected('No completed matching FPGA download. Explicit download with actuator power off is required')
    overlay = Overlay(str(bit), download=False)
    uart = overlay.ip_dict['robot_uart']['parameters']
    for key, value in {'C_BAUDRATE':115200,'C_DATA_BITS':8,'C_USE_PARITY':0,
                       'C_S_AXI_ACLK_FREQ_HZ':100000000}.items():
        if int(uart[key]) != value: raise Rejected('Unexpected UART metadata: '+key)
    if int(overlay.ip_dict['robot_gpio']['parameters']['C_GPIO_WIDTH']) != 32:
        raise Rejected('Unexpected GPIO width')
    if download:
        overlay.download()  # Unconditional when explicitly requested.
    after = _identity(_state())
    if after[0] != str(bit) or not after[1] or after[2] != digest:
        raise Rejected('FPGA download record does not match the requested firmware')
    if not download and after != before:
        raise Rejected('FPGA changed while attaching')
    overlay._robot_download_identity = after
    assert_overlay_current(overlay)
    return overlay
