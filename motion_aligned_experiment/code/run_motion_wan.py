"""Launch the isolated motion-progressive bridge through the existing runner."""

from __future__ import annotations

import sys

import wan_saswa_integration
from motion_progressive import motion_progressive_wan13b_flat_attention


def main() -> None:
    # The replacement is process-local.  No repository source file is edited.
    wan_saswa_integration.progressive_wan13b_flat_attention = (
        motion_progressive_wan13b_flat_attention)
    from run_wan13b_saswa import main as bridge_main
    sys.argv = [sys.argv[0], "--saswa-mode", "progressive",
                "--saswa-backend", "flex", *sys.argv[1:]]
    bridge_main()


if __name__ == "__main__":
    main()
