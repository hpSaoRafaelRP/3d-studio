"""Run official neural inference and bake a diffuse texture on a headless CPU.
Only caller-controlled local files are accepted; no network input or uploads here.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch, trimesh, rembg, moderngl
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resolution", type=int, choices=(128,256), default=256)
    p.add_argument("--texture-size", type=int, choices=(512,1024), default=1024)
    a = p.parse_args()
    sys.path.insert(0, str(a.upstream.resolve()))
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground
    from tsr.bake_texture import bake_texture
    a.out.mkdir(parents=True, exist_ok=True)
    model = TSR.from_pretrained(str(a.weights.resolve()), config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(8192)
    model.to("cpu").eval()
    im = resize_foreground(remove_background(Image.open(a.input), rembg.new_session()), .85)
    x = np.asarray(im).astype(np.float32) / 255.0
    x = x[:, :, :3] * x[:, :, 3:4] + (1-x[:, :, 3:4])*.5
    im = Image.fromarray((x*255).astype(np.uint8))
    t = time.monotonic()
    with torch.no_grad():
        scene = model([im], device="cpu")
        mesh = model.extract_mesh(scene, False, resolution=a.resolution)[0]
        bake = bake_texture(mesh, model, scene[0], a.texture_size)
    elapsed = time.monotonic()-t
    assert len(mesh.faces) and len(mesh.vertices) and np.isfinite(mesh.vertices).all()
    uv = np.asarray(bake["uvs"])
    assert np.isfinite(uv).all() and uv.min() >= -1e-5 and uv.max() <= 1.00001
    mapping = np.asarray(bake["vmapping"])
    faces = np.asarray(bake["indices"])
    v = mesh.vertices[mapping]
    normals = mesh.vertex_normals[mapping]
    rgba = np.clip(bake["colors"],0,1)
    coverage = float((rgba[:,:,3]>0).mean())
    assert coverage > .01
    # Use RGB diffuse atlas; alpha indicates atlas coverage, not material transparency.
    tex = Image.fromarray((rgba[:,:,:3]*255).astype(np.uint8)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    tex.save(a.out/"texture.png")
    mat = PBRMaterial(name="basecolor", baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.8)
    out = trimesh.Trimesh(vertices=v, faces=faces, vertex_normals=normals, process=False, visual=TextureVisuals(uv=uv, material=mat))
    out.export(a.out/"mesh.glb")
    with (a.out/"mesh.obj").open("w") as f:
        f.write("mtllib mesh.mtl\n")
        for x in v: f.write("v %.8f %.8f %.8f\n" % tuple(x))
        for x in uv: f.write("vt %.8f %.8f\n" % tuple(x))
        for x in normals: f.write("vn %.8f %.8f %.8f\n" % tuple(x))
        f.write("usemtl basecolor\n")
        for face in faces:
            f.write("f "+" ".join(f"{i+1}/{i+1}/{i+1}" for i in face)+"\n")
    (a.out/"mesh.mtl").write_text("newmtl basecolor\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nmap_Kd texture.png\n")
    # Check serialized glTF structure; UV seams make vertex count higher than geometric mesh.
    import struct
    with (a.out/"mesh.glb").open("rb") as f:
        magic, version, total, length, kind = struct.unpack("<5I", f.read(20))
        gltf = json.loads(f.read(length))
    assert magic == 0x46546c67 and version == 2 and total == (a.out/"mesh.glb").stat().st_size
    assert gltf.get("images") and gltf.get("materials") and gltf.get("textures")
    assert "TEXCOORD_0" in gltf["meshes"][0]["primitives"][0]["attributes"]
    for filename in ("mesh.obj","mesh.glb"):
        check = trimesh.load(a.out/filename, force="mesh", process=False)
        assert len(check.faces)==len(faces) and np.isfinite(check.vertices).all()
    report = dict(engine="official TripoSR CPU", resolution=a.resolution,
                  texture_size=a.texture_size, texture_coverage=coverage,
                  vertices=len(mesh.vertices), uv_vertices=len(v), triangles=len(faces),
                  watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                  components=len(mesh.split(only_watertight=False)), seconds=elapsed,
                  input_sha256=sha(a.input), material="diffuse atlas; roughness/metallic constants, not inferred PBR",
                  files={f:dict(bytes=(a.out/f).stat().st_size,sha256=sha(a.out/f)) for f in ("mesh.obj","mesh.mtl","mesh.glb","texture.png")})
    (a.out/"validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":
    main()
