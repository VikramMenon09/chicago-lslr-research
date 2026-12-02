import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fetch_data


class CensusResponse(io.BytesIO):
    def getheader(self, name):
        return str(len(self.getvalue()))


class BrokenResponse(CensusResponse):
    def __iter__(self):
        yield self.readline()
        raise OSError("connection closed")


class CensusDownloadTests(unittest.TestCase):
    def test_interruption_retry_and_cache_integrity(self):
        data = b"GEO_ID|estimate\n1400000US17031001|1\n1400000US17031002|2\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(fetch_data, "RAW", Path(temp)):
            dest = Path(temp) / "acs" / "x.dat"
            dest.parent.mkdir()
            dest.write_bytes(b"old incomplete file")
            with patch("urllib.request.urlopen", return_value=BrokenResponse(data)):
                with self.assertRaises(OSError):
                    fetch_data._acs_cook_tracts("x")
            self.assertEqual(dest.read_bytes(), b"old incomplete file")
            self.assertFalse(fetch_data.acs_cache_valid("x"))
            with patch("urllib.request.urlopen", return_value=CensusResponse(data)) as get:
                fetch_data._acs_cook_tracts("x")
                fetch_data._acs_cook_tracts("x")
                self.assertEqual(get.call_count, 1)
            self.assertEqual(dest.read_bytes(), data)
            dest.write_bytes(b"changed")
            self.assertFalse(fetch_data.acs_cache_valid("x"))


if __name__ == "__main__":
    unittest.main()
