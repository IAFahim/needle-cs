import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from zipfile import ZipFile

spec = importlib.util.spec_from_file_location("resolve_cactus", Path(__file__).with_name("resolve-cactus.py"))
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)
NEEDLE, WHISTLE = "a" * 64, "b" * 64
LOCK = f"file {NEEDLE} 100 needle3 needle3.cact hf/needle3.cact\nfile {WHISTLE} 200 whistle whistle.cact hf/whistle/whistle.cact"


def fixture(needle=NEEDLE, content=None):
    text = f'''
WHISTLE = "whistle"
MIRAGE = "mirage"
ENGINE_REPO = "Cactus-Compute/cactus"
ENGINE_VERSION = "4.7.9"
ENGINE_REVISION = "{'c' * 40}"
MANIFEST_SHA256 = "{'d' * 64}"
MODEL_REPOS = {{3: "Cactus-Compute/needle3", WHISTLE: "Cactus-Compute/whistle"}}
MODEL_SHA256 = {{3: "{needle}", WHISTLE: "{WHISTLE}"}}
MODEL_REVISIONS = {{3: "{'e' * 40}", WHISTLE: "{'f' * 40}"}}
raise RuntimeError("Never execute release contents")
'''
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr(job.NATIVE, text if content is None else content)
    return archive.getvalue()


def source(data):
    with ZipFile(io.BytesIO(data)) as archive:
        return archive.read(job.NATIVE).decode()


APPROVED_FIXTURE = job.fetch_shape(source(fixture()))


def metadata(data):
    def wheel(v, yanked=False):
        return {"filename": f"cactus_compute-{v}-py3-none-any.whl",
                "size": len(data), "digests": {"sha256": hashlib.sha256(data).hexdigest()},
                "url": f"https://files.pythonhosted.org/{v}", "yanked": yanked}
    return {"info": {"name": "cactus-compute"}, "releases": {
        "4.3.1": [wheel("4.3.1")], "4.10.0": [wheel("4.10.0")],
        "99.0.0rc1": [wheel("99.0.0rc1")], "88.0.0": [wheel("88.0.0", True)]}}


class ResolveTest(unittest.TestCase):
    def test_numeric_latest_and_immutable_native_tuple(self):
        d = fixture()
        seen = []
        def read(url, host):
            seen.append((url, host))
            return d
        result = job.resolve(metadata(d), read, LOCK, APPROVED_FIXTURE)
        self.assertEqual(seen, [("https://files.pythonhosted.org/4.10.0", "files.pythonhosted.org")])
        self.assertEqual(result["version"], "4.10.0")
        self.assertEqual(job.engine_lock(result), f"revision engine4 {'c' * 40}\nmanifest engine4 4.7.9 {'d' * 64}\n")

    def test_plant_wheel_drift(self):
        d = fixture()
        with self.assertRaisesRegex(ValueError, "bytes do not match"):
            job.resolve(metadata(d), lambda *_: d[:-1] + bytes([d[-1] ^ 1]), LOCK)

    def test_plant_weight_change(self):
        d = fixture(needle="6" * 64)
        with self.assertRaisesRegex(ValueError, "different needle3 weights"):
            job.resolve(metadata(d), lambda *_: d, LOCK, APPROVED_FIXTURE)

    def test_no_silent_older_fallback(self):
        m = metadata(fixture())
        m["releases"]["4.10.0"][0]["filename"] = "different-4.10.0.tar.gz"
        with self.assertRaisesRegex(ValueError, "4.10.0 has no unique supported"):
            job.select_release(m)

    def test_duplicate_version_metadata(self):
        source = 'ENGINE_VERSION = "4.2.2"\nENGINE_VERSION = "4.3.3"'
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            job.fetch_constants(source)

    def test_disallow_computed_artifact_url(self):
        with self.assertRaises(ValueError):
            job.fetch_constants('ENGINE_VERSION = lookup()')

    def test_post_releases_count_as_stable(self):
        d = fixture()
        m = metadata(d)
        m["releases"]["4.10.0.post1"] = [{**m["releases"]["4.10.0"][0],
                                         "filename":"cactus_compute-4.10.0.post1-py3-none-any.whl"}]
        self.assertEqual(job.resolve(m, lambda *_: d, LOCK, APPROVED_FIXTURE)["version"], "4.10.0.post1")

    def test_mutated_fetcher_metadata_cannot_be_accepted(self):
        for change in ("MODEL_SHA256[3] = '6' * 64", "MODEL_SHA256.update({3:'6' * 64})", "alias = MODEL_SHA256"):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "pinned declaration"):
                job.fetch_constants("MODEL_SHA256 = {}\n" + change)

    def test_latest_fetcher_values_rotate_but_new_runtime_recipe_fails(self):
        body = source(fixture()).replace("4.7.9", "4.8.0") + "\n# packaging comment\n"
        wheel = fixture(content=body)
        self.assertEqual(job.resolve(metadata(wheel), lambda *_: wheel, LOCK, APPROVED_FIXTURE)["native"]["version"], "4.8.0")
        change = "\ndef update_hashes(hashes):\n    hashes[3] = '6' * 64\nupdate_hashes(MODEL_SHA256)\n"
        wheel = fixture(content=body + change)
        with self.assertRaisesRegex(ValueError, "fetcher recipe changed"):
            job.resolve(metadata(wheel), lambda *_: wheel, LOCK, APPROVED_FIXTURE)

    def test_model_selector_cannot_alias_needle(self):
        body = source(fixture()).replace('WHISTLE:', '"whistle":')
        for name in ("WHISTLE", "MIRAGE"):
            with self.subTest(name=name):
                wheel = fixture(content=body.replace(f'{name} = "{name.lower()}"', f"{name} = 3"))
                with self.assertRaisesRegex(ValueError, "fetcher recipe changed"):
                    job.resolve(metadata(wheel), lambda *_: wheel, LOCK, APPROVED_FIXTURE)

    def test_host_fails_before_network(self):
        with self.assertRaisesRegex(ValueError, "Unexpected download host"):
            job.download("https://files.pythonhosted.org.evil.invalid/a", "files.pythonhosted.org")


if __name__ == "__main__":
    unittest.main()
