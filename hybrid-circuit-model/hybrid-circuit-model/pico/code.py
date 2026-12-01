# Pico mouse bridge (goal 2). CircuitPython; needs the adafruit_hid library in /lib.
# NOT YET RUN on a Pico.
#
# Reads the two real line voltages and moves the second computer's mouse:
#   line 1 -> x speed, line 2 -> y speed, relative to each line's resting level.
# Wiring (share a ground with the ULX3S):
#   GP26 (ADC0) <- line 1 at the jack tip      GP27 (ADC1) <- line 2 at ring 1
#   GP15 <- arm switch to GND (nothing moves unless it is closed)
#   GP14 <- optional pen line from the FPGA (3.3 V = left button held)
#   GND  <- jack sleeve / ULX3S GND
# Keep both line voltages within 0-3.3 V (the bridge caps them at about 2.6 V).

import time

import analogio
import board
import digitalio
import usb_hid
from adafruit_hid.mouse import Mouse

GAIN = 60.0          # pixels per report per volt away from rest
DEAD_BAND = 0.015    # volts; ignore smaller offsets so the cursor rests still
MAX_STEP = 12        # largest move per report, pixels
PERIOD = 0.008       # seconds between reports (125 Hz)

mouse = Mouse(usb_hid.devices)
line1 = analogio.AnalogIn(board.GP26)
line2 = analogio.AnalogIn(board.GP27)
arm = digitalio.DigitalInOut(board.GP15)
arm.switch_to_input(pull=digitalio.Pull.UP)          # closed switch pulls it low = armed
pen = digitalio.DigitalInOut(board.GP14)
pen.switch_to_input(pull=digitalio.Pull.DOWN)
led = digitalio.DigitalInOut(board.LED)
led.switch_to_output(value=False)


def volts(a, n=16):
    return sum(a.value for _ in range(n)) / n / 65535 * 3.3


def rest_levels(seconds=1.0):
    """Average each line while the model is quiet, as its 'no movement' level."""
    end = time.monotonic() + seconds
    s1 = s2 = n = 0
    while time.monotonic() < end:
        s1 += volts(line1)
        s2 += volts(line2)
        n += 1
    return s1 / n, s2 / n


def step(offset):
    if abs(offset) < DEAD_BAND:
        return 0
    return max(-MAX_STEP, min(MAX_STEP, int(round(GAIN * offset))))


rest1, rest2 = rest_levels()
pressed = False
while True:
    armed = not arm.value
    led.value = armed
    if not armed:
        if pressed:
            mouse.release(Mouse.LEFT_BUTTON)
            pressed = False
        rest1, rest2 = 0.98 * rest1 + 0.02 * volts(line1), 0.98 * rest2 + 0.02 * volts(line2)
        time.sleep(PERIOD)
        continue
    dx = step(volts(line1) - rest1)
    dy = -step(volts(line2) - rest2)                  # screen y grows downward
    if dx or dy:
        mouse.move(x=dx, y=dy)
    want = pen.value
    if want and not pressed:
        mouse.press(Mouse.LEFT_BUTTON)
        pressed = True
    elif not want and pressed:
        mouse.release(Mouse.LEFT_BUTTON)
        pressed = False
    time.sleep(PERIOD)
