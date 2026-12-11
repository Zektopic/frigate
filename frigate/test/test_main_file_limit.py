"""main() must raise the open file limit before it starts any process."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import frigate.__main__ as frigate_main


class _Stop(Exception):
    pass


class TestMainRaisesFileLimitFirst(unittest.TestCase):
    def test_file_limit_is_raised_before_the_forkserver_starts(self) -> None:
        # The fork-context Manager is the first thing main() starts, and the
        # forkserver that every later Frigate process is forked from starts
        # after it, from this process. Raising the limit first means they all
        # inherit it.
        calls: list[str] = []

        def get_context(method=None):
            calls.append(f"context:{method}")
            return SimpleNamespace(Manager=start_manager)

        def start_manager():
            calls.append("manager")
            raise _Stop

        with (
            patch.object(
                frigate_main,
                "set_file_limit",
                side_effect=lambda: calls.append("file_limit"),
            ),
            patch.object(frigate_main.mp, "get_context", side_effect=get_context),
            self.assertRaises(_Stop),
        ):
            frigate_main.main()

        self.assertEqual(calls, ["file_limit", "context:fork", "manager"])


if __name__ == "__main__":
    unittest.main()
