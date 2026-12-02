#!/usr/bin/env bash
set -euo pipefail
: "${RUNNER_TEMP:?}"
git init "$RUNNER_TEMP/TripoSR"
git -C "$RUNNER_TEMP/TripoSR" remote add origin https://github.com/VAST-AI-Research/TripoSR.git
git -C "$RUNNER_TEMP/TripoSR" fetch --depth 1 origin 107cefdc244c39106fa830359024f6a2f1c78871
git -C "$RUNNER_TEMP/TripoSR" checkout --detach FETCH_HEAD
cd "$RUNNER_TEMP/TripoSR"
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy==1.26.4' 'huggingface-hub<1' 'rembg[cpu]==2.0.61' ninja cmake pybind11 'scikit-image==0.25.2'
grep -vE '^(git\+|gradio|rembg|huggingface-hub)' requirements.txt > "$RUNNER_TEMP/requirements-cpu.txt"
python -m pip install -r "$RUNNER_TEMP/requirements-cpu.txt" 'numpy==1.26.4' 'huggingface-hub==0.17.3'
python - <<'PY'
from pathlib import Path
p = Path("tsr/models/isosurface.py")
s = p.read_text()
old = "from torchmcubes import marching_cubes"
assert old in s
p.write_text(s.replace(old, """from skimage.measure import marching_cubes as skimage_marching_cubes

def marching_cubes(level, threshold):
    v, f, _, _ = skimage_marching_cubes(level.detach().cpu().numpy(), level=threshold, allow_degenerate=False)
    return torch.from_numpy(v[:, ::-1].copy()), torch.from_numpy(f.copy()).long()
"""))
p = Path("tsr/bake_texture.py")
s = p.read_text()
old = "moderngl.create_context(standalone=True)"
assert old in s
p.write_text(s.replace(old, 'moderngl.create_context(standalone=True, backend="egl")'))
PY
python -c 'from tsr.models.isosurface import MarchingCubeHelper; import moderngl; c=moderngl.create_context(standalone=True, backend="egl"); print(c.info["GL_RENDERER"]); c.release()'
mkdir -p "$RUNNER_TEMP/weights"
for f in config.yaml model.ckpt; do
  curl --fail --location --retry 2 "https://huggingface.co/stabilityai/TripoSR/resolve/main/$f" -o "$RUNNER_TEMP/weights/$f"
done
cd "$RUNNER_TEMP/weights"
sha256sum -c <<'EOF'
74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62  config.yaml
429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee  model.ckpt
EOF
