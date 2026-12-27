import unittest,tempfile
from pathlib import Path
from hbed.paths import PUBLISHED, verify_engine
from hbed.inputs import reconstruct
from hbed.tables import export
class Tests(unittest.TestCase):
    def test_exact_source_profile_hashes(self):
        verify_engine()
    def test_resource_and_demand_reconstruction(self):
        p=reconstruct()
        self.assertEqual(p["hours"],8760)
        self.assertEqual(p["cyclic_boundary_hours"],3)
        self.assertAlmostEqual(p["pv_annual_kwh_per_kwp"],1612.559)
        self.assertAlmostEqual(p["wind_annual_kwh_per_kw"],2377.736)
    def test_manuscript_tables(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(export(PUBLISHED/"data",Path(d),check=True),10)
if __name__ == "__main__":
    unittest.main()
