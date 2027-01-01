"""Tests of the RIAA plugin, run against the built riaa.so.

Build it first with "make ladspa", then: python3 -m pytest tests

The plugin is loaded directly and fed with single impulses, so no audio
tools and no installed plugin are needed. HOME points to an empty
directory, because the plugin reads its saved settings from there.
"""

import cmath
import ctypes
import math
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent / "riaa.so"
RATES = [44100, 48000, 88200, 96000, 176400, 192000]

# Ports, in the order of riaa_ladspa.c
GAIN, SUBSONIC, RIAA, DECLICK, SPIKE_DB, SPIKE_MS = range(6)
NOTCH, NOTCH_FREQ, NOTCH_Q, STORE, CLIPPED, CLICKS = range(6, 12)
INPUT_L, INPUT_R, OUTPUT_L, OUTPUT_R = range(14, 18)
CONTROLS = 14

Data = ctypes.c_float
Handle = ctypes.c_void_p


class Descriptor(ctypes.Structure):
    pass


Instantiate = ctypes.CFUNCTYPE(Handle, ctypes.POINTER(Descriptor), ctypes.c_ulong)
Connect = ctypes.CFUNCTYPE(None, Handle, ctypes.c_ulong, ctypes.POINTER(Data))
Simple = ctypes.CFUNCTYPE(None, Handle)
Run = ctypes.CFUNCTYPE(None, Handle, ctypes.c_ulong)
SetGain = ctypes.CFUNCTYPE(None, Handle, Data)

Descriptor._fields_ = [
    ("UniqueID", ctypes.c_ulong),
    ("Label", ctypes.c_char_p),
    ("Properties", ctypes.c_int),
    ("Name", ctypes.c_char_p),
    ("Maker", ctypes.c_char_p),
    ("Copyright", ctypes.c_char_p),
    ("PortCount", ctypes.c_ulong),
    ("PortDescriptors", ctypes.POINTER(ctypes.c_int)),
    ("PortNames", ctypes.POINTER(ctypes.c_char_p)),
    ("PortRangeHints", ctypes.c_void_p),
    ("ImplementationData", ctypes.c_void_p),
    ("instantiate", Instantiate),
    ("connect_port", Connect),
    ("activate", Simple),
    ("run", Run),
    ("run_adding", Run),
    ("set_run_adding_gain", SetGain),
    ("deactivate", Simple),
    ("cleanup", Simple),
]


@pytest.fixture(scope="session")
def descriptor():
    library = ctypes.CDLL(str(PLUGIN))
    library.ladspa_descriptor.restype = ctypes.POINTER(Descriptor)
    library.ladspa_descriptor.argtypes = [ctypes.c_ulong]
    return library.ladspa_descriptor(0).contents


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


class Plugin:
    """One instance. Settings are applied after activate(), which overwrites
    the controls with the saved ones."""

    def __init__(self, descriptor, rate, **settings):
        self.descriptor = descriptor
        self.handle = descriptor.instantiate(descriptor, rate)
        assert self.handle
        self.controls = (Data * CONTROLS)()
        for port in range(CONTROLS):
            descriptor.connect_port(
                self.handle, port,
                ctypes.cast(ctypes.byref(self.controls, port * 4), ctypes.POINTER(Data)))
        descriptor.activate(self.handle)
        for name, value in settings.items():
            self.controls[globals()[name]] = value

    def run(self, left, right=None):
        right = left if right is None else right
        count = len(left)
        buffers = [(Data * count)(*left), (Data * count)(*right),
                   (Data * count)(), (Data * count)()]
        for port, buffer in zip((INPUT_L, INPUT_R, OUTPUT_L, OUTPUT_R), buffers):
            self.descriptor.connect_port(
                self.handle, port, ctypes.cast(buffer, ctypes.POINTER(Data)))
        self.descriptor.run(self.handle, count)
        return list(buffers[2]), list(buffers[3])

    def close(self):
        self.descriptor.cleanup(self.handle)


@pytest.fixture
def plugin(descriptor):
    instances = []

    def create(rate=48000, **settings):
        instances.append(Plugin(descriptor, rate, **settings))
        return instances[-1]

    yield create
    for instance in instances:
        instance.close()


def response_db(plugin, rate, frequencies):
    """Level at each frequency, from the answer to a single impulse."""
    output, _ = plugin.run([1.0] + [0.0] * (rate // 2))
    levels = []
    for frequency in frequencies:
        step = cmath.exp(-2j * math.pi * frequency / rate)
        total, factor = 0j, 1 + 0j
        for sample in output:
            total += sample * factor
            factor *= step
        levels.append(20 * math.log10(abs(total)))
    return levels


def riaa_db(frequency):
    """The RIAA playback curve, time constants 3180, 318 and 75 us."""
    s = 2j * math.pi * frequency
    return 20 * math.log10(abs(
        (1 + s * 318e-6) / ((1 + s * 3180e-6) * (1 + s * 75e-6))))


@pytest.mark.parametrize("rate", RATES)
def test_follows_the_riaa_curve(plugin, rate):
    frequencies = [1000, 20, 50, 100, 500, 2000, 5000, 10000]
    levels = response_db(plugin(rate, RIAA=1), rate, frequencies)
    for frequency, level in zip(frequencies, levels):
        expected = riaa_db(frequency) - riaa_db(1000)
        # The digital filter rises towards half the sample rate: at 44.1 kHz
        # it is 0.7 dB too loud at 10 kHz.
        assert level - levels[0] == pytest.approx(expected, abs=0.8), frequency


def test_passes_the_signal_unchanged_when_everything_is_off(plugin):
    left = [math.sin(i / 7) * 0.5 for i in range(1000)]
    right = [math.cos(i / 5) * 0.5 for i in range(1000)]
    out_left, out_right = plugin().run(left, right)
    assert out_left == pytest.approx(left, abs=1e-6)
    assert out_right == pytest.approx(right, abs=1e-6)


@pytest.mark.parametrize("gain", [-20, 6])
def test_applies_the_gain(plugin, gain):
    output, _ = plugin(GAIN=gain).run([0.1] * 10)
    assert output == pytest.approx([0.1 * 10 ** (gain / 20)] * 10, rel=1e-4)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("order", [1, 2])
def test_subsonic_filter_keeps_the_music(plugin, rate, order):
    at_20, at_1000 = response_db(plugin(rate, SUBSONIC=order), rate, [20, 1000])
    # Wide limits, see the next test.
    assert at_20 == pytest.approx(-3, abs=1.2)
    assert at_1000 == pytest.approx(0, abs=0.1)


INEXACT = pytest.mark.xfail(strict=True, reason=(
    "32-bit numbers are not exact enough for 20 Hz at a high sample rate"))


@pytest.mark.parametrize("rate, order", [(rate, 1) for rate in RATES] + [
    pytest.param(rate, 2, marks=INEXACT if rate >= 96000 else ()) for rate in RATES])
def test_subsonic_filter_removes_rumble(plugin, rate, order):
    level, = response_db(plugin(rate, SUBSONIC=order), rate, [5])
    assert level == pytest.approx({1: -12.3, 2: -24.1}[order], abs=2)


def test_notch_removes_only_its_frequency(plugin):
    settings = {"NOTCH": 1, "NOTCH_FREQ": 50, "NOTCH_Q": 10}
    at_50, at_100, at_1000 = response_db(plugin(**settings), 48000, [50, 100, 1000])
    assert at_50 < -30
    assert at_100 == pytest.approx(0, abs=0.5)
    assert at_1000 == pytest.approx(0, abs=0.1)


def test_counts_clipped_samples(plugin):
    instance = plugin()
    instance.run([0.5, 1.5, -1.5, 1.0], [0.0, 0.0, 2.0, 0.0])
    assert instance.controls[CLIPPED] == 3


def test_declick_removes_a_click(plugin):
    music = [math.sin(2 * math.pi * 440 * i / 48000) * 0.05 for i in range(16384)]
    damaged = list(music)
    for i in range(8000, 8010):
        damaged[i] = 0.9
    instance = plugin(DECLICK=1, SPIKE_DB=20, SPIKE_MS=1)
    output, _ = instance.run(damaged)
    assert instance.controls[CLICKS] >= 1
    assert max(map(abs, output[7990:8020])) < 0.2


def test_declick_is_off_by_default(plugin):
    instance = plugin()
    output, _ = instance.run([0.0] * 8000 + [0.9] * 10 + [0.0] * 8000)
    assert instance.controls[CLICKS] == 0
    assert max(output) == pytest.approx(0.9)


def test_settings_are_stored_the_first_time(plugin, home):
    plugin(STORE=1).run([0.0] * 16)
    assert (home / ".state/ladspa/riaa.ini").exists()


def test_reports_when_settings_cannot_be_stored(plugin, home, capfd):
    (home / ".state").write_text("a file, not a directory")
    plugin(STORE=1).run([0.0] * 16)
    assert "Cannot save settings" in capfd.readouterr().err


def test_settings_are_stored_and_loaded(plugin, home):
    (home / ".state/ladspa").mkdir(parents=True)
    first = plugin(GAIN=-6.5, SUBSONIC=2, RIAA=1, SPIKE_DB=15, SPIKE_MS=2,
                   NOTCH_FREQ=60, NOTCH_Q=5, STORE=1)
    first.run([0.0] * 16)
    assert (home / ".state/ladspa/riaa.ini").exists()
    assert first.controls[STORE] == 0
    second = plugin()
    assert list(second.controls)[:STORE] == pytest.approx(
        [-6.5, 2, 1, 0, 15, 2, 0, 60, 5])


def test_refuses_an_unknown_sample_rate(descriptor):
    assert not descriptor.instantiate(descriptor, 22050)
