"""Build a private PYNQ video backend with a Waveshare 1024x600 mode.

Runs on the PYNQ board. Never installs or replaces the system PYNQ package.
Compiling/importing this module does not access FPGA registers.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sysconfig

ROOT = Path(__file__).resolve().parent
PYNQ_NATIVE = Path('/home/xilinx/pynq/lib/_pynq').resolve()
SOURCE = PYNQ_NATIVE / '_video'
BUILD = ROOT / 'native_waveshare'
COPY = BUILD / 'source'
MODE = '''
/* Waveshare 7inch HDMI LCD (C), official EDID totals/porches/clock.
 * hmax/vmax are total minus one in the original PYNQ VideoMode struct.
 * Sync polarity uses the conventional CVT -H/+V setting; vendor table
 * does not list polarity. Actual panel acceptance requires a bench test.
 */
static const VideoMode VMODE_1024x600_WAVESHARE = {
    .label = "1024x600 Waveshare EDID",
    .width = 1024, .height = 600,
    .hps = 1072, .hpe = 1168, .hmax = 1311, .hpol = 0,
    .vps = 603, .vpe = 613, .vmax = 623, .vpol = 1,
    .freq = 49.0
};
'''


def main():
    if not SOURCE.is_dir():
        raise RuntimeError('Installed PYNQ native sources not found')
    BUILD.mkdir(exist_ok=True)
    shutil.copytree(SOURCE, COPY, dirs_exist_ok=True)
    modes = COPY / 'video_modes.h'
    text = modes.read_text()
    marker = '#endif /* VIDEO_MODES_H_ */'
    assert text.count(marker) == 1
    modes.write_text(text.replace(marker, MODE + '\n' + marker))
    display = COPY / '_display.c'
    text = display.read_text()
    marker = '            default:'
    assert text.count(marker) == 1
    text = text.replace(marker, '''            case 5:
                DisplaySetMode(self->display, &VMODE_1024x600_WAVESHARE);
                break;
''' + marker)
    display.write_text(text)
    entry = COPY / '_video.c'
    text = entry.read_text()
    assert text.count('PyInit__video(void)') == 1
    entry.write_text(text.replace('PyInit__video(void)', 'PyInit__video_waveshare(void)')
                    .replace('"_video",', '"_video_waveshare",'))
    standalone = PYNQ_NATIVE / 'embeddedsw/lib/bsp/standalone/src/common'
    common = PYNQ_NATIVE / 'common/armv7l'
    includes = [COPY, COPY/'bsp/gpio', COPY/'bsp/vtc', standalone, common,
                standalone.parent/'arm/cortexa9',
                standalone.parent/'arm/cortexa9/gcc',
                standalone.parent/'arm/common',
                standalone.parent/'arm/common/gcc',
                Path(sysconfig.get_paths()['include'])]
    names = ['_video.c', '_display.c', '_capture.c', 'video_display.c',
             'video_capture.c', 'py_xgpio.c', 'py_xvtc.c', 'utils.c']
    sources = [COPY/name for name in names]
    # Python wrappers build configs from the overlay addresses at runtime.
    # Bare-metal generated lookup tables and DeviceId startup code do not apply.
    sources += [p for p in (COPY/'bsp/gpio').glob('*.c')
                if not p.name.endswith(('_g.c', '_sinit.c'))]
    sources += [p for p in (COPY/'bsp/vtc').glob('*.c')
                if not p.name.endswith(('_g.c', '_sinit.c'))]
    sources.append(standalone/'xil_assert.c')
    destination = BUILD / ('_video_waveshare' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = ['gcc', '-shared', '-fPIC', '-O2', '-fcommon', '-DNDEBUG',
               '-o', str(destination)]
    command += ['-I'+str(path) for path in includes]
    command += [str(path) for path in sources]
    command += ['-lm']
    subprocess.run(command, check=True)
    spec = importlib.util.spec_from_file_location('_video_waveshare', destination)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, '_display') and hasattr(module, '_capture')
    record = {'status': 'BUILD_AND_IMPORT_OK', 'module': str(destination),
              'system_module_unchanged': True,
              'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
              'timing_source': 'https://docs.waveshare.net/7inch_HDMI_LCD_C/',
              'pixel_clock_mhz': 49, 'h_total': 1312, 'v_total': 624,
              'sync_polarity': 'CVT convention -H +V; panel test pending'}
    (BUILD/'build_result.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
