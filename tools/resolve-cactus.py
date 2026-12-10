import argparse
import ast
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

PYPI = "https://pypi.org/pypi/cactus-compute/json"
ENGINE = "Cactus-Compute/cactus"
NATIVE = "cactus/agent/fetch.py"
LIMIT = 16 * 1024 * 1024
APPROVED_FETCH_SHAPE = "958d2237c659f9397f02f5fd864238f6097685dbefa6d7ceacced41fe3342ced"
STABLE = re.compile(r"(?:([0-9]+)!)?([0-9]+(?:\.[0-9]+){0,5})(?:\.post([0-9]+))?")
PRERELEASE = re.compile(r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+(?:\.post[0-9]+)?(?:\.dev[0-9]+)?|(?:\.post[0-9]+)?\.dev[0-9]+)")
FIELDS = {"WHISTLE", "MIRAGE", "ENGINE_REPO", "ENGINE_VERSION", "ENGINE_REVISION",
          "MANIFEST_SHA256", "MODEL_REPOS", "MODEL_SHA256", "MODEL_REVISIONS"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identifier(value, pattern, field):
    require(isinstance(value, str) and re.fullmatch(pattern, value), f"Invalid {field}")
    return value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def download(url, host):
    require((urlsplit(url).scheme, urlsplit(url).netloc) == ("https", host), f"Unexpected download host: {url}")
    with urlopen(url, timeout=30) as response:
        final = urlsplit(response.geturl())
        require((final.scheme, final.netloc) == ("https", host), f"Unexpected download redirect: {response.geturl()}")
        data = response.read(LIMIT + 1)
    require(len(data) <= LIMIT, f"Download too large: {url}")
    return data


def select_release(metadata):
    require(metadata["info"]["name"].casefold() == "cactus-compute", "Unexpected PyPI project")
    versions = []
    for version, files in metadata["releases"].items():
        if not any(not f["yanked"] for f in files) or PRERELEASE.fullmatch(version):
            continue
        match = STABLE.fullmatch(version)
        require(match, f"Unsupported stable version metadata {version!r}; refusing older fallback")
        epoch, release, post = match.groups()
        numbers = tuple(map(int, release.split(".")))
        versions.append(((int(epoch or 0), numbers + (0,) * (6 - len(numbers)), -1 if post is None else int(post)), version, files))
    require(versions, "No stable cactus-compute release")
    _, version, files = max(versions)
    wheels = [f for f in files if not f["yanked"] and f["filename"] == f"cactus_compute-{version}-py3-none-any.whl"]
    require(len(wheels) == 1, f"Current stable {version} has no unique supported Python wheel; inspect packaging")
    wheel = wheels[0]
    identifier(wheel["digests"]["sha256"], r"[0-9a-f]{64}", "wheel SHA-256")
    return version, wheel


def fetch_constants(body):
    tree = ast.parse(body)
    declarations = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in FIELDS:
                require(name not in declarations, f"Duplicate upstream fetcher declaration: {name}")
                declarations[name] = node
    targets = {node.targets[0] for node in declarations.values()}

    def protected(value):
        while isinstance(value, (ast.Subscript, ast.Attribute)):
            value = value.value
        return isinstance(value, ast.Name) and value.id in FIELDS

    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            require(not protected(node) or node in targets, "Upstream fetcher mutates a pinned declaration")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and protected(node.func.value):
            require(node.func.attr in {"get", "items", "keys", "values", "copy"}, "Upstream fetcher mutates a pinned declaration")
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and isinstance(node.value, ast.Name):
            require(node.value.id not in FIELDS, "Upstream fetcher aliases a pinned declaration")
    names = {}
    for name, node in declarations.items():
        require(name not in names, f"Duplicate upstream fetcher declaration: {name}")
        value = node.value
        if isinstance(value, ast.Dict):
            keys = [names[k.id] if isinstance(k, ast.Name) else ast.literal_eval(k) for k in value.keys]
            require(len(set(keys)) == len(keys), f"Duplicate key in {name}")
            names[name] = dict(zip(keys, map(ast.literal_eval, value.values)))
        else:
            names[name] = ast.literal_eval(value)
    return names


def fetch_shape(body):
    tree = ast.parse(body)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in FIELDS - {"WHISTLE", "MIRAGE", "ENGINE_REPO"}:
            node.value = ast.Constant(None)
    def normalized(node):
        if isinstance(node, ast.AST):
            return [type(node).__name__, {key: normalized(value) for key, value in ast.iter_fields(node)
                                         if key != "type_params" or value != []}]
        if isinstance(node, list):
            return [normalized(value) for value in node]
        if isinstance(node, (bytes, complex)) or node is Ellipsis:
            return {"literal": repr(node)}
        return node

    return sha(json.dumps(normalized(tree), sort_keys=True, separators=(",", ":")).encode())


def resolve(metadata, fetch, lock, approved_shape=None):
    version, wheel = select_release(metadata)
    data = fetch(wheel["url"], "files.pythonhosted.org")
    digest = wheel["digests"]["sha256"]
    require(len(data) == wheel["size"] and sha(data) == digest, "Current Cactus Python wheel bytes do not match PyPI")
    with ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.infolist() if m.filename == NATIVE]
        require(len(members) == 1 and members[0].file_size < 262144, "Unexpected Cactus fetcher format")
        body = archive.read(members[0])
        info = fetch_constants(body)
        shape = fetch_shape(body)
        require(shape == (APPROVED_FETCH_SHAPE if approved_shape is None else approved_shape),
                f"Latest Cactus fetcher recipe changed ({shape}); review its behavior before adoption")
    require(info["ENGINE_REPO"] == ENGINE, "Upstream native asset repository changed")
    native = {"version": identifier(info["ENGINE_VERSION"], r"[0-9]+\.[0-9]+\.[0-9]+", "native version"),
              "revision": identifier(info["ENGINE_REVISION"], r"[0-9a-f]{40}", "native revision"),
              "manifest_sha256": identifier(info["MANIFEST_SHA256"], r"[0-9a-f]{64}", "native manifest SHA-256")}
    models = {}
    rows = [line.split() for line in lock.splitlines()]
    for key, model in ((3, "needle3"), ("whistle", "whistle")):
        require(info["MODEL_REPOS"][key] == f"Cactus-Compute/{model}", f"Unexpected upstream {model} repository")
        weight = identifier(info["MODEL_SHA256"][key], r"[0-9a-f]{64}", f"{model} SHA-256")
        expected = [r[1] for r in rows if len(r) == 6 and r[0] == "file" and r[3:5] == [model, f"{model}.cact"]]
        require(expected == [weight], f"Current Cactus uses different {model} weights; review model migration separately")
        models[model] = {"revision": identifier(info["MODEL_REVISIONS"][key], r"[0-9a-f]{40}", f"{model} revision"),
                         "sha256": weight}
    return {"package": "cactus-compute", "version": version,
            "wheel": {"name": wheel["filename"], "sha256": digest, "size": len(data), "url": wheel["url"]},
            "fetcher_shape_sha256": shape, "native": native, "models": models}


def engine_lock(receipt):
    n = receipt["native"]
    return f"revision engine4 {n['revision']}\nmanifest engine4 {n['version']} {n['manifest_sha256']}\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-lock", type=Path, default=Path(__file__).with_name("ref.lock"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    receipt = resolve(json.loads(download(PYPI, "pypi.org")), download, a.ref_lock.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "upstream.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (a.out / "engine.lock").write_text(engine_lock(receipt))
    print(f"cactus-compute {receipt['version']} uses native {receipt['native']['version']}; both model byte hashes match")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, SyntaxError) as exc:
        raise SystemExit(f"Current Cactus reference not adopted: {exc}") from exc
