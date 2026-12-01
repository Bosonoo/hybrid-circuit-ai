"""The byte protocol between the PC and the ULX3S bridge (see fpga/bridge_top.v)."""
from __future__ import annotations

STEP, CONFIG, REPLY = 0xA5, 0xC3, 0x5A
FULL_SCALE_V = 3.3            # the audio DAC's swing at code 15
CODES = 15
V_PER_CODE = FULL_SCALE_V / CODES
ADC_VREF = 3.3                # assumed until calibration measures it
ADC_MAX = 4095


def checksum(body):
    return sum(body) & 0xFF


def volts_to_target(v):
    """DAC target as 4.12 fixed point for an open-circuit voltage v (volts)."""
    code = min(max(v / V_PER_CODE, 0.0), 15.999)
    return int(round(code * 4096))


def target_to_volts(t):
    return t / 4096.0 * V_PER_CODE


def step_frame(seq, v_left, v_right, flags=0):
    tl, tr = volts_to_target(v_left), volts_to_target(v_right)
    body = [seq & 0xFF, tl >> 8, tl & 0xFF, tr >> 8, tr & 0xFF, flags & 0xFF]
    return bytes([STEP] + body + [checksum(body)])


def config_frame(cap=12, ch_left=0, ch_right=1, adc_cmd=0x0804, use_id=True):
    body = [cap & 0x0F, ch_left & 0x0F, ch_right & 0x0F, adc_cmd >> 8, adc_cmd & 0xFF, 1 if use_id else 0]
    return bytes([CONFIG] + body + [checksum(body)])


def parse_reply(b):
    """Returns dict(seq, adc_left, adc_right (ADC codes, float), lines_off, cap) or raises ValueError."""
    if len(b) != 8 or b[0] != REPLY:
        raise ValueError(f"bad reply header: {b!r}")
    if checksum(b[1:7]) != b[7]:
        raise ValueError("bad reply checksum")
    return dict(seq=b[1],
                adc_left=((b[2] << 8) | b[3]) / 16.0,
                adc_right=((b[4] << 8) | b[5]) / 16.0,
                lines_off=bool(b[6] & 0x80),
                cap=b[6] & 0x0F)


def adc_to_volts(code, vref=ADC_VREF):
    return code / ADC_MAX * vref
