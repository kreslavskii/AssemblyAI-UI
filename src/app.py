"""Compatibility entry point for the main NiceGUI interface."""


def main() -> None:
    """Start the local application."""
    from NiceGUI.app import main as run

    run()
