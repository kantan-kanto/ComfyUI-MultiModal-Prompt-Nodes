from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent


class RootAsPlainDirectory:
    # The repository root is a ComfyUI package whose __init__.py uses relative
    # imports. Collect it as a plain directory so pytest never imports it.
    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if path == ROOT:
            return pytest.Dir.from_parent(parent, path=path)
        return None


def pytest_configure(config):
    # A conftest hook would not apply here: pytest asks the parent directory's
    # conftests how to collect a directory, so register a global plugin.
    config.pluginmanager.register(RootAsPlainDirectory())
