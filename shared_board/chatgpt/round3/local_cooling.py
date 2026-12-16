"""Lower the laptop duty cycle on long CUDA fits. Does not alter any data."""
import subprocess
import time


def cool():
    # Called at existing synchronisation points, opt-in on a local laptop.
    def temp():
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, check=True, text=True, timeout=10)
        return max(int(t.strip()) for t in r.stdout.splitlines())
    t = temp()
    if t >= 80:
        while t >= 77:
            time.sleep(2)
            t = temp()
    elif t >= 77:
        time.sleep(.75)
