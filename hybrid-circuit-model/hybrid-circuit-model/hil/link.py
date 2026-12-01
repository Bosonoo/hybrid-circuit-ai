"""The serial link to the real board (needs pyserial)."""
from __future__ import annotations

FTDI_VID = 0x0403
FT231X_PID = 0x6015          # the ULX3S's USB-serial chip, on its US1 port


def find_port():
    """The COM port of the ULX3S's US1 USB-serial chip (an FTDI FT231X)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    ftdi = [p for p in ports if p.vid == FTDI_VID]
    cands = [p for p in ftdi if p.pid == FT231X_PID] or ftdi
    named = [p for p in cands
             if "ULX3S" in " ".join(str(x) for x in (p.description, p.product, p.manufacturer) if x).upper()]
    pick = named or cands
    if len(pick) == 1:
        return pick[0].device
    seen = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    if not pick:
        raise RuntimeError(f"no FTDI serial port found (ports seen: {seen}). Is the board plugged into US1?")
    raise RuntimeError(f"more than one FTDI serial port ({seen}); pass --port COMx")


class SerialLink:
    def __init__(self, port="auto", baud=1_000_000, timeout=0.05):
        import serial  # pyserial
        if port in (None, "", "auto"):
            port = find_port()
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.ser.reset_input_buffer()

    def send(self, frame):
        self.ser.write(frame)

    def exchange(self, frame):
        self.ser.write(frame)
        reply = self.ser.read(8)
        if len(reply) != 8:
            raise TimeoutError(f"board replied with {len(reply)} of 8 bytes")
        return reply

    def resync(self):
        """Drop anything half-received, after a lost or garbled reply."""
        self.ser.reset_input_buffer()

    def drain(self):
        """Read and discard whatever has arrived; returns how many bytes that was."""
        n = self.ser.in_waiting
        if n:
            self.ser.read(n)
        return n

    def close(self):
        self.ser.close()
