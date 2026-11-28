"""utils/move_figures.py: every entry of the source folder moves to the target, the
source folder stays, and an existing name in the target stops the whole move."""
from pathlib import Path
import sys
import tempfile
import unittest

import _bootstrap

sys.path.insert(0, str(_bootstrap.ROOT / "utils"))
from move_figures import move_figures  # noqa: E402


def make_source(tmp):
    source = Path(tmp) / "figure"
    (source / "analysis").mkdir(parents=True)
    (source / "run_a.png").write_bytes(b"png")
    (source / "run_a.npz").write_bytes(b"npz")
    (source / "analysis" / "curves.png").write_bytes(b"nested")
    return source


class TestMoveFigures(unittest.TestCase):
    def test_defaults_are_the_project_folders(self):
        self.assertEqual(move_figures.__defaults__,
                         (_bootstrap.ROOT / "figure", _bootstrap.ROOT / "temp_figure"))

    def test_everything_moves_and_the_source_folder_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = make_source(tmp), Path(tmp) / "temp_figure"
            moved = move_figures(source, target)
            self.assertEqual([path.name for path in moved], ["analysis", "run_a.npz", "run_a.png"])
            self.assertEqual(list(source.iterdir()), [])
            self.assertEqual((target / "run_a.png").read_bytes(), b"png")
            self.assertEqual((target / "analysis" / "curves.png").read_bytes(), b"nested")
            self.assertEqual(move_figures(source, target), [])   # nothing left to move

    def test_an_existing_name_stops_the_whole_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = make_source(tmp), Path(tmp) / "temp_figure"
            target.mkdir()
            (target / "run_a.png").write_bytes(b"earlier")
            with self.assertRaises(FileExistsError):
                move_figures(source, target)
            self.assertEqual(sorted(path.name for path in source.iterdir()),
                             ["analysis", "run_a.npz", "run_a.png"])
            self.assertEqual((target / "run_a.png").read_bytes(), b"earlier")

    def test_a_missing_source_moves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(move_figures(Path(tmp) / "figure", Path(tmp) / "temp_figure"), [])


if __name__ == "__main__":
    unittest.main()
