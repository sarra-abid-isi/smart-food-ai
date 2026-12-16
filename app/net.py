"""Helpers to open the app from a phone on the same Wi-Fi network."""
from __future__ import annotations

import socket


def lan_ip() -> str | None:
    """IP address of this computer on the local network (e.g. 192.168.1.23).

    Opens a UDP socket towards a private address: no packet is actually sent,
    the OS just picks the network interface it would use.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
    except OSError:
        return None
    if ip.startswith("127.") or ip == "0.0.0.0":
        return None
    return ip


def lan_url(port: int = 5000) -> str | None:
    ip = lan_ip()
    return f"http://{ip}:{port}/" if ip else None


def qr_svg(text: str) -> str | None:
    """QR code as an inline SVG string (None if the qrcode package is missing)."""
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        return None
    img = qrcode.make(text, image_factory=qrcode.image.svg.SvgPathImage, border=2)
    svg = img.to_string(encoding="unicode")
    # make it scale with its container
    return svg.replace('width="', 'data-w="', 1).replace('height="', 'data-h="', 1)


def print_qr(text: str) -> None:
    """Print a QR code in the terminal (ignored if the console can't show it)."""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.print_ascii(invert=True)
    except Exception:
        pass
