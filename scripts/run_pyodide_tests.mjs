import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

// Pyodide errors make Node print a megabyte-long minified source line before the
// Python traceback, and CI logs cut that line off together with the traceback.
// Report only the error and its stack.
process.on("uncaughtException", (error) => {
  console.error(error instanceof Error ? (error.stack ?? `${error.name}: ${error.message}`) : error);
  process.exit(1);
});

function parseArguments(argv) {
  const parsed = {};
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || value === undefined) {
      throw new Error(`Invalid arguments: ${argv.join(" ")}`);
    }
    parsed[key.slice(2)] = value;
  }
  return parsed;
}

function writeVirtualFile(pyodide, source, destination) {
  pyodide.FS.mkdirTree(path.posix.dirname(destination));
  pyodide.FS.writeFile(destination, fs.readFileSync(source));
}

function copyTree(pyodide, source, destination) {
  const stat = fs.statSync(source);
  if (stat.isDirectory()) {
    pyodide.FS.mkdirTree(destination);
    for (const entry of fs.readdirSync(source)) {
      if (entry === "__pycache__" || entry.endsWith(".pyc")) {
        continue;
      }
      copyTree(pyodide, path.join(source, entry), path.posix.join(destination, entry));
    }
    return;
  }
  writeVirtualFile(pyodide, source, destination);
}

const options = parseArguments(process.argv.slice(2));
const mode = options.mode;
const repositoryRoot = path.resolve(options["repository-root"]);
const runtimeDir = path.resolve(options["runtime-dir"]);
const expectedPyodideVersion = options["expected-pyodide-version"];
const wheelModes = new Set(["wheel-guide-smoke", "source-tests", "extras-smoke"]);
const guideModes = new Set(["wheel-guide-smoke", "published-guide-smoke"]);
if (!["html-smoke", ...wheelModes, "published-guide-smoke"].includes(mode)) {
  throw new Error(`Unsupported Pyodide harness mode: ${mode}`);
}
if (wheelModes.has(mode) && !options.wheel) {
  throw new Error(`${mode} requires --wheel PATH`);
}
if ((mode === "source-tests" || mode === "extras-smoke") && !options["expected-wandas-version"]) {
  throw new Error(`${mode} requires an expected Wandas version`);
}
const lockedConstraints = fs
  .readFileSync(path.join(repositoryRoot, "scripts", "pyodide", "requirements.txt"), "utf8")
  .split("\n")
  .map((line) => line.trim())
  .filter((line) => line && !line.startsWith("#"));

if (mode === "html-smoke") {
  const browserExample = fs.readFileSync(
    path.join(repositoryRoot, "examples", "pyodide", "index.html"),
    "utf8",
  );
  const versionMatches = [...browserExample.matchAll(/const WANDAS_VERSION = "(\d+\.\d+\.\d+)";/g)];
  if (versionMatches.length !== 1) {
    throw new Error("Browser example must pin exactly one Wandas release version");
  }
  const browserVersion = versionMatches[0][1];
  const expectedWandasVersion = options["expected-wandas-version"];
  if (expectedWandasVersion && browserVersion !== expectedWandasVersion) {
    throw new Error(`Browser example pins ${browserVersion}, expected ${expectedWandasVersion}`);
  }

  const requiredFragments = [
    `https://cdn.jsdelivr.net/pyodide/v${expectedPyodideVersion}/full/pyodide.js`,
    `const PYODIDE_VERSION = "${expectedPyodideVersion}";`,
    `const WANDAS_VERSION = "${browserVersion}";`,
    'await pyodide.loadPackage("micropip")',
    'await micropip.install(',
    'constraints=[',
    '"wandas==${WANDAS_VERSION}"',
    ...lockedConstraints.map((constraint) => `"${constraint}"`),
    'import wandas as wd',
    "wd.from_numpy(",
    "low_pass_filter(cutoff=1_000)",
    "wd.read(",
    "pyfetch(",
    'type="file"',
    "CORS",
    "URL.revokeObjectURL(",
  ];
  const missingFragments = requiredFragments.filter(
    (fragment) => !browserExample.includes(fragment),
  );
  if (missingFragments.length > 0) {
    throw new Error(
      `Browser example is missing required fragments: ${missingFragments.join(", ")}`,
    );
  }
  if (browserExample.includes('"dask==')) {
    throw new Error("Browser example must use Pyodide's bundled Dask version");
  }

  // The live demo editor must load the same Pyodide, Wandas, and constraints.
  const browserEditor = fs.readFileSync(
    path.join(repositoryRoot, "examples", "pyodide", "editor.html"),
    "utf8",
  );
  const editorFragments = [
    '<script src="./mini-coi.js" scope="./"></script>',
    `"interpreter": "https://cdn.jsdelivr.net/pyodide/v${expectedPyodideVersion}/full/pyodide.mjs"`,
    `"wandas==${browserVersion}"`,
    ...lockedConstraints.map((constraint) => `"${constraint}"`),
    'type="py-editor" env="wandas" setup',
    "wd.read(",
    "signal.describe()",
    "pyscript.current_target = _cell_figure_target",
    'type="file"',
    "URL.revokeObjectURL(",
  ];
  const missingEditorFragments = editorFragments.filter(
    (fragment) => !browserEditor.includes(fragment),
  );
  if (missingEditorFragments.length > 0) {
    throw new Error(
      `Browser editor is missing required fragments: ${missingEditorFragments.join(", ")}`,
    );
  }
  if ((browserEditor.match(/"wandas==/g) ?? []).length !== 1 || browserEditor.includes('"dask==')) {
    throw new Error("Browser editor must pin Wandas once and use Pyodide's bundled Dask");
  }
  console.error("Browser example and editor source consistency passed");
  console.log(browserVersion);
  process.exitCode = 0;
  process.exit();
}

const pyodideModulePath = path.join(runtimeDir, "node_modules", "pyodide", "pyodide.mjs");
const pyodideModule = await import(pathToFileURL(pyodideModulePath).href);
if (pyodideModule.version !== expectedPyodideVersion) {
  throw new Error(
    `Loaded Pyodide ${pyodideModule.version}, expected ${expectedPyodideVersion}`,
  );
}

const pyodide = await pyodideModule.loadPyodide();
console.log(`Runtime: Pyodide ${pyodideModule.version} / ${pyodide.runPython("import sys; sys.version")}`);

await pyodide.loadPackage("micropip");
pyodide.globals.set("wandas_locked_constraints_json", JSON.stringify(lockedConstraints));

let localWheelUri;
if (wheelModes.has(mode)) {
  const wheelPath = path.resolve(options.wheel);
  const virtualWheel = `/work/dist/${path.basename(wheelPath)}`;
  writeVirtualFile(pyodide, wheelPath, virtualWheel);
  localWheelUri = `emfs:${virtualWheel}`;
}

if (guideModes.has(mode)) {
  const wandasInstallSpec =
    mode === "wheel-guide-smoke" ? localWheelUri : options["wandas-install-spec"];
  const expectedWandasVersion = options["expected-wandas-version"];
  if (!wandasInstallSpec || !expectedWandasVersion) {
    throw new Error(`${mode} requires a Wandas install spec and expected version`);
  }

  pyodide.globals.set("wandas_install_spec", wandasInstallSpec);
  pyodide.globals.set("expected_wandas_version", expectedWandasVersion);
  pyodide.globals.set("index_wait_seconds", Number(options["index-wait-seconds"] ?? 0));
  pyodide.runPython(
    fs.readFileSync(path.join(repositoryRoot, "scripts", "pyodide", "install_when_listed.py"), "utf8"),
  );
  await pyodide.runPythonAsync(`
import importlib.metadata
import json
from io import BytesIO

import micropip

await install_when_listed(
    micropip.install,
    wandas_install_spec,
    constraints=json.loads(wandas_locked_constraints_json),
    wait_seconds=index_wait_seconds,
)

import matplotlib.pyplot as plt
import numpy as np
import soundfile
import wandas as wd

actual_version = importlib.metadata.version("wandas")
if actual_version != expected_wandas_version:
    raise RuntimeError(
        f"Installed Wandas {actual_version}, expected {expected_wandas_version}"
    )

sampling_rate = 8_000
time = np.arange(sampling_rate, dtype=np.float64) / sampling_rate
samples = (
    0.6 * np.sin(2 * np.pi * 440 * time)
    + 0.2 * np.sin(2 * np.pi * 1_800 * time)
)
original = wd.from_numpy(
    samples,
    sampling_rate=sampling_rate,
    label="browser guide install smoke",
    ch_labels=["mono"],
)
filtered = original.low_pass_filter(cutoff=1_000)
filtered_values = filtered.to_numpy()
if (
    filtered.sampling_rate != sampling_rate
    or filtered.n_channels != 1
    or filtered_values.shape != samples.shape
    or not np.isfinite(filtered_values).all()
    or np.allclose(filtered_values, samples)
):
    raise RuntimeError("Wandas artifact failed the browser guide smoke")

figure, axis = plt.subplots(figsize=(4, 2))
original.plot(ax=axis, color="0.65", label="original")
filtered.plot(ax=axis, color="C0", label="1 kHz low-pass")
png = BytesIO()
figure.savefig(png, format="png")
plt.close(figure)
if not png.getvalue().startswith(b"\\x89PNG\\r\\n\\x1a\\n"):
    raise RuntimeError("Wandas artifact failed to render a PNG")

generated_wav_path = "/tmp/wandas-guide-smoke.wav"
filtered.to_wav(generated_wav_path)
round_trip = wd.read(generated_wav_path)
if (
    round_trip.sampling_rate != sampling_rate
    or round_trip.n_channels != 1
    or round_trip.to_numpy().shape != samples.shape
):
    raise RuntimeError("Wandas artifact failed the WAV round trip")

print(
    "Browser guide install: "
    f"Wandas {actual_version}, soundfile {soundfile.__version__}, "
    f"Matplotlib {importlib.metadata.version('matplotlib')}"
)
`);
  process.exitCode = 0;
} else if (mode === "extras-smoke") {
  // Checks the optional-feature rows of the support matrix in
  // docs/src/how-to/pyodide-browser.md. Update that table when this changes.
  pyodide.globals.set("wandas_wheel_uri", localWheelUri);
  pyodide.globals.set("expected_wandas_version", options["expected-wandas-version"]);
  await pyodide.runPythonAsync(`
import importlib.metadata
import json

import micropip

constraints = json.loads(wandas_locked_constraints_json)
await micropip.install(wandas_wheel_uri, constraints=constraints)

import numpy as np
import wandas as wd

actual_version = importlib.metadata.version("wandas")
if actual_version != expected_wandas_version:
    raise RuntimeError(f"Installed Wandas {actual_version}, expected {expected_wandas_version}")

sampling_rate = 48_000
time = np.arange(sampling_rate // 2, dtype=np.float64) / sampling_rate
frame = wd.from_numpy(
    0.02 * np.sin(2 * np.pi * 1_000 * time),
    sampling_rate=sampling_rate,
    ch_units="Pa",
)


def expect_install_hint(name, call, extra):
    try:
        call()
    except ImportError as error:
        if f'pip install "wandas[{extra}]"' not in str(error):
            raise RuntimeError(f"{name}: ImportError does not name wandas[{extra}]: {error}") from error
    else:
        raise RuntimeError(f"{name} ran without its optional dependency; update the Pyodide support matrix")


# Before any extra is installed, each optional feature must fail with an
# install hint instead of silently doing nothing.
expect_install_hint("loudness_zwst", frame.loudness_zwst, "psychoacoustic")
expect_install_hint("noct_spectrum", lambda: frame.noct_spectrum(fmin=100, fmax=5_000), "psychoacoustic")
expect_install_hint("WDF save", lambda: frame.save("/tmp/extras-smoke.wdf"), "io")
expect_install_hint("hpss_harmonic", lambda: frame.hpss_harmonic().data, "effects")

await micropip.install(["mosqito", "h5netcdf[h5py]"], constraints=constraints)

loudness = frame.loudness_zwst()
if loudness.shape != (1,) or not np.isfinite(loudness).all() or loudness[0] <= 0:
    raise RuntimeError(f"loudness_zwst returned {loudness!r}")
sharpness = frame.sharpness_din_st()
if sharpness.shape != (1,) or not np.isfinite(sharpness).all():
    raise RuntimeError(f"sharpness_din_st returned {sharpness!r}")
roughness = frame.roughness_dw()
if roughness.n_channels != 1 or not np.isfinite(roughness.data).all():
    raise RuntimeError("roughness_dw returned non-finite values")
bands = frame.noct_spectrum(fmin=100, fmax=5_000)
if not np.isfinite(bands.data).all():
    raise RuntimeError("noct_spectrum returned non-finite values")
frame.save("/tmp/extras-smoke.wdf")
loaded = wd.ChannelFrame.load("/tmp/extras-smoke.wdf")
if loaded.shape != frame.shape or not np.array_equal(loaded.data, frame.data):
    raise RuntimeError("WDF round trip changed the frame")

print(
    "Pyodide extras: "
    f"mosqito {importlib.metadata.version('mosqito')}, "
    f"h5py {importlib.metadata.version('h5py')}; "
    "librosa (wandas[effects]) stays unavailable with an install hint"
)
`);
  pyodide.globals.delete("wandas_wheel_uri");
  pyodide.globals.delete("expected_wandas_version");
  process.exitCode = 0;
} else {
  copyTree(pyodide, path.join(repositoryRoot, "tests", "core"), "/work/tests/core");
  copyTree(
    pyodide,
    path.join(repositoryRoot, "tests", "pyodide"),
    "/work/tests/pyodide",
  );
  writeVirtualFile(
    pyodide,
    path.join(repositoryRoot, "tests", "__init__.py"),
    "/work/tests/__init__.py",
  );
  writeVirtualFile(
    pyodide,
    path.join(repositoryRoot, "tests", "frame_helpers.py"),
    "/work/tests/frame_helpers.py",
  );
  writeVirtualFile(
    pyodide,
    path.join(repositoryRoot, "scripts", "run_pyodide_tests.py"),
    "/work/run_pyodide_tests.py",
  );

  await pyodide.loadPackage("pytest");
  pyodide.globals.set("wandas_wheel_uri", localWheelUri);
  pyodide.globals.set("expected_wandas_version", options["expected-wandas-version"]);
  await pyodide.runPythonAsync(`
import importlib.metadata
import json
import micropip

await micropip.install(
    wandas_wheel_uri,
    constraints=json.loads(wandas_locked_constraints_json),
)

actual_version = importlib.metadata.version("wandas")
if actual_version != expected_wandas_version:
    raise RuntimeError(
        f"Installed Wandas {actual_version}, expected {expected_wandas_version}"
    )
`);
  pyodide.globals.delete("wandas_wheel_uri");
  pyodide.globals.delete("expected_wandas_version");

  const exitCode = pyodide.runPython(`
import runpy

runpy.run_path("/work/run_pyodide_tests.py")["main"]()
`);
  process.exitCode = Number(exitCode);
}

pyodide.globals.delete("wandas_locked_constraints_json");
