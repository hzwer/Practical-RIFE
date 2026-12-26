"""Reproduce the fixed Practical-RIFE4.26 table samples with one command."""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "benchmarks/manifest426.json"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fetch(url, path, limit=128*1048576, byte_range=None):
    """Bounded transfers with cached completed files and atomic replacement."""
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = byte_range[1]-byte_range[0]+1 if byte_range else None
    if path.exists() and (expected is None or path.stat().st_size == expected):
        return
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    error = None
    for attempt in range(2):
        temporary = path.with_suffix(path.suffix+".partial")
        try:
            started = time.monotonic()
            with requests.get(url, headers=headers, stream=True, timeout=(10, 40)) as response:
                response.raise_for_status()
                if byte_range:
                    prefix = f"bytes {byte_range[0]}-{byte_range[1]}/"
                    if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(prefix):
                        raise RuntimeError("Source did not honor the requested byte range")
                count = 0
                with temporary.open("wb") as target:
                    for chunk in response.iter_content(262144):
                        count += len(chunk)
                        if count > (expected or limit):
                            raise RuntimeError("Download exceeds the configured size limit")
                        target.write(chunk)
                        if time.monotonic()-started > 180:
                            raise TimeoutError("Download exceeded180 seconds; completed cache files are kept")
                if expected is not None and count != expected:
                    raise RuntimeError("Incomplete source range")
            temporary.replace(path)
            return
        except Exception as exc:
            error = exc
            print(f"Download retry {attempt+1}/2: {path.name}: {exc}", flush=True)
    raise RuntimeError(f"Cannot download {url}: {error}") from error


def url_for(args, source, asset, dataset=False):
    prefix = "datasets/" if dataset else ""
    return f"{args.hf_endpoint.rstrip('/')}/{prefix}{source['repo']}/resolve/{source['revision']}/{asset}"


def prepare_model(args, config):
    if args.model_dir:
        folder = args.model_dir.resolve()
    else:
        source = config["model"]
        archive = args.cache / source["asset"]
        fetch(url_for(args, source, source["asset"]), archive)
        if sha(archive) != source["archive_sha256"]:
            raise RuntimeError("4.26 model archive checksum mismatch")
        folder = args.cache / "model"
        with zipfile.ZipFile(archive) as zipped:
            for entry in zipped.infolist():
                name = Path(entry.filename)
                if name.is_absolute() or ".." in name.parts:
                    raise RuntimeError("Unsafe model archive entry")
                if entry.is_dir() or "__MACOSX" in name.parts or name.suffix not in (".py", ".pkl"):
                    continue
                target = folder / name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zipped.read(entry))
        matches = list(folder.glob("*/flownet.pkl"))
        if len(matches) != 1:
            raise RuntimeError("Expected one4.26 checkpoint in the archive")
        folder = matches[0].parent
    if sha(folder/"flownet.pkl") != config["model"]["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint is not the fixed4.26 model")
    return folder


def ready(inputs, case):
    return all((inputs/case["path"]/f"im{i}.png").exists() and (inputs/case["path"]/f"im{i}.png").stat().st_size > 0 for i in (1, 2, 3))


def prepare_vimeo(args, config):
    cases = config["domains"]["vimeo"]
    if all(ready(args.inputs, case) for case in cases):
        return
    import pyarrow.parquet as pq
    from PIL import Image
    source = config["sources"]["vimeo"]
    folder = args.cache/"vimeo-source"
    url = url_for(args, source, source["asset"], dataset=True)
    chunks = [(offset, min(end, offset+8388607)) for start, end in source["ranges"]
              for offset in range(start, end+1, 8388608)]
    def download(part):
        fetch(url, folder/f"{part[0]}.bin", byte_range=part)
        print("Vimeo source chunk ready", part[0], flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, chunks))
    parquet = folder/"source.parquet"
    if not parquet.exists() or parquet.stat().st_size != source["size"]:
        with parquet.open("wb") as stream:
            stream.truncate(source["size"])
    with parquet.open("r+b") as target:
        for start, end in chunks:
            target.seek(start)
            with (folder/f"{start}.bin").open("rb") as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    target.write(chunk)
    table = pq.ParquetFile(parquet).read_row_groups(source["row_groups"])
    indexes = {sid: index for index, sid in enumerate(table.column("sequence_id").to_pylist())}
    for case in cases:
        index = indexes[case["id"]]
        destination = args.inputs/case["path"]
        destination.mkdir(parents=True, exist_ok=True)
        for label in ("im1", "im2", "im3"):
            image = Image.open(io.BytesIO(table.column(label)[index].as_py()["bytes"])).convert("RGB")
            if image.size != (448, 256):
                raise RuntimeError("Vimeo source dimensions changed")
            image.save(destination/(label+".png"))


def prepare_atd(args, config):
    source = config["sources"]["atd"]
    tasks = [(case, i, asset) for case in config["domains"]["atd"]
             for i, asset in enumerate(case["source_frames"], 1)]
    def download(task):
        case, i, asset = task
        fetch(url_for(args, source, asset, dataset=True),
              args.inputs/case["path"]/f"im{i}.png", 8*1048576)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, tasks))


def prepare_2k(args, config):
    import cv2
    cases = config["domains"]["2k"]
    if all(ready(args.inputs, case) for case in cases):
        return
    source = config["sources"]["2k"]
    folder = args.cache/"2k-source"
    folder.mkdir(parents=True, exist_ok=True)
    indices = sorted({index for case in cases for index in case["indices"]})
    chunk_size = 524288
    for count in (16, 32, 48, 64):
        def download(i):
            fetch(source["url"], folder/f"{i:03d}.bin",
                  byte_range=(i*chunk_size, (i+1)*chunk_size-1))
            print("2K source chunk ready", i+1, "/", count, flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(download, range(count)))
        prefix = folder/"prefix.mp4"
        with prefix.open("wb") as target:
            for i in range(count):
                with (folder/f"{i:03d}.bin").open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1048576), b""):
                        target.write(chunk)
        expression = "+".join(f"eq(n\\,{index})" for index in indices)
        result = subprocess.run(
            [args.ffmpeg, "-v", "error", "-filter_threads", "1", "-threads", str(args.threads),
             "-i", str(prefix), "-vf", "select="+expression, "-frames:v", str(len(indices)),
             "-fps_mode", "vfr", "-threads", "1", "-y", str(folder/"frame%04d.png")],
            capture_output=True, text=True, timeout=300)
        files = [folder/f"frame{i:04d}.png" for i in range(1, len(indices)+1)]
        if not all(path.exists() and path.stat().st_size > 0 for path in files):
            print("2K source prefix not yet sufficient:", result.stderr[-300:], flush=True)
            continue
        materialize_2k(args, cases, dict(zip(indices, files)))
        return
    raise RuntimeError("Source frames unavailable within32MiB prefix")



def materialize_2k(args, cases, mapping):
    """Use one fixed resize per source frame and share it between triplets."""
    import cv2
    folder = args.cache/"2k-source"/"resized"
    folder.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for index, source in sorted(mapping.items()):
        target = folder/f"frame{index:04d}.png"
        image = cv2.imread(str(source))
        if image is None or image.shape != (2160, 3840, 3):
            raise RuntimeError("Expected true3840x2160 source frames")
        resized = cv2.resize(image, (2560, 1440), interpolation=cv2.INTER_AREA)
        if not target.exists() or target.stat().st_size == 0:
            temporary = target.with_name(target.stem+".tmp.png")
            if not cv2.imwrite(str(temporary), resized):
                raise RuntimeError("Cannot write2K frame")
            temporary.replace(target)
        else:
            import numpy as np
            if not np.array_equal(cv2.imread(str(target)), resized):
                raise RuntimeError("Existing2K frame does not match fixed resize")
        prepared[index] = target
    for case in cases:
        destination = args.inputs/case["path"]
        destination.mkdir(parents=True, exist_ok=True)
        for i, index in enumerate(case["indices"], 1):
            target = destination/f"im{i}.png"
            temporary = target.with_suffix(".png.tmp")
            if temporary.exists():
                temporary.unlink()
            try:
                os.link(prepared[index], temporary)
            except OSError:
                shutil.copyfile(prepared[index], temporary)
            temporary.replace(target)

def evaluate(args, config, model_dir, domain):
    import cv2
    import numpy as np
    import torch
    import lpips
    from model import warplayer
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use a CUDA PyTorch environment")
    spec = importlib.util.spec_from_file_location("benchmark_ifnet426", model_dir/"IFNet_HDv3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    network = module.IFNet().eval()
    state = torch.load(model_dir/"flownet.pkl", map_location="cpu", weights_only=True)
    result = network.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=False)
    if result.missing_keys or any(not key.startswith(("teacher.", "caltime.")) for key in result.unexpected_keys):
        raise RuntimeError("4.26 inference weights did not match the archived network")
    network.to(device)
    metric = lpips.LPIPS(net="alex", version="0.1", pnet_rand=False).cpu().eval()
    output = args.output/domain
    output.mkdir(parents=True, exist_ok=True)
    cases = config["domains"][domain]
    protocol = {"model_sha256":config["model"]["checkpoint_sha256"],
                "manifest_sha256":sha(CONFIG), "device":args.device,
                "threads":args.threads, "precision":"FP32", "scale":1,
                "torch":torch.__version__, "numpy":np.__version__,
                "opencv":cv2.__version__, "platform":platform.platform(),
                "latency":"warmed model-forward only; loading, transfers, quantization, LPIPS and PNG writing excluded",
                "warmup_calls_per_shape":2, "metric":"LPIPS AlexNetv0.1 evaluation-resolution RGBuint8 nearest-round/clamp [-1,1]",
                "metric_head_sha256":sha(Path(lpips.__file__).parent/"weights/v0.1/alex.pth"),
                "metric_trunk_sha256":sha(Path(torch.hub.get_dir())/"checkpoints/alexnet-owt-7be5be79.pth")}
    if (output/"protocol.json").exists() and json.loads((output/"protocol.json").read_text()) != protocol:
        raise RuntimeError("Existing results use different settings; select another output directory")
    save(output/"protocol.json", protocol)
    rows = json.loads((output/"cases.json").read_text()) if (output/"cases.json").exists() else []
    complete = {row["id"] for row in rows}
    warmed = set()
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def predict(a, b):
        return network(torch.cat((a, b), 1), timestep=.5, scale_list=[16, 8, 4, 2, 1])[2][-1]
    def tensor(image, destination=device):
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()[None].to(destination)/255
    def score_tensor(image):
        return tensor(image, torch.device("cpu"))*2-1
    with torch.inference_mode():
        for case in cases:
            if case["id"] in complete:
                continue
            images = [cv2.imread(str(args.inputs/case["path"]/f"im{i}.png")) for i in (1, 2, 3)]
            if any(image is None for image in images):
                raise RuntimeError("Missing input for "+case["id"])
            a, gt, b = images
            h, w = a.shape[:2]
            if [w, h] != case["dimensions"] or gt.shape != a.shape or b.shape != a.shape:
                raise RuntimeError("Native input dimensions changed")
            pw, ph = ((w-1)//128+1)*128, ((h-1)//128+1)*128
            ta, tb = [torch.nn.functional.pad(tensor(image), (0, pw-w, 0, ph-h)) for image in (a, b)]
            if (pw, ph) not in warmed:
                for _ in range(2):
                    predict(ta, tb)
                warmed.add((pw, ph))
            synchronize()
            started = time.perf_counter()
            prediction = predict(ta, tb)
            synchronize()
            elapsed = 1000*(time.perf_counter()-started)
            rgb = np.rint(prediction[0, :, :h, :w].clamp(0, 1).cpu().permute(1, 2, 0).numpy()*255).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
            del prediction, ta, tb
            truth = gt[:, :, ::-1].copy()
            value = float(metric(score_tensor(rgb), score_tensor(truth)).item())
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite LPIPS")
            rows.append({"id":case["id"], "LPIPS":value, "forward_ms":elapsed,
                         "input_sha256":[sha(args.inputs/case["path"]/f"im{i}.png") for i in (1, 2, 3)]})
            save(output/"cases.json", rows)
            print(domain, len(rows), "/64", case["id"], "LPIPS", value, "latency_ms", elapsed, flush=True)
    if len(rows) != 64:
        raise RuntimeError("Each domain requires64 cases")
    summary = {"cases":64, "LPIPS":float(np.mean([row["LPIPS"] for row in rows])),
               "mean_latency_ms":float(np.mean([row["forward_ms"] for row in rows]))}
    save(output/"summary.json", summary)
    (output/"DONE").write_text("64cases complete\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("all", "vimeo", "2k", "atd"), default="all")
    parser.add_argument("--cache", type=Path, default=REPO/".benchmark426/cache")
    parser.add_argument("--inputs", type=Path, default=REPO/".benchmark426/inputs")
    parser.add_argument("--output", type=Path, default=REPO/".benchmark426/results")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--ffmpeg", help="override the FFmpeg executable")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = json.loads(CONFIG.read_text())
    if args.domain in ("all", "2k") and not all(ready(args.inputs, case) for case in config["domains"]["2k"]):
        if not args.ffmpeg:
            try:
                import imageio_ffmpeg
                args.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                args.ffmpeg = shutil.which("ffmpeg")
        if not args.ffmpeg:
            parser.error("Install imageio-ffmpeg or pass --ffmpeg to prepare 2K samples from the native4K source")
    domains = ("vimeo", "atd", "2k") if args.domain == "all" else (args.domain,)
    args.cache.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(args, config)
    summaries = {}
    for domain in domains:
        print("Preparing64 cases:", domain, flush=True)
        {"vimeo":prepare_vimeo, "atd":prepare_atd, "2k":prepare_2k}[domain](args, config)
        summaries[domain] = evaluate(args, config, model_dir, domain)
        print("DOMAIN_DONE", domain, summaries[domain], flush=True)
    result = {"model":"4.26", "scale":1, "device":args.device, "threads":args.threads,
              "domains":summaries, "mean_LPIPS":None, "mean_latency_ms":None}
    if len(summaries) == 3:
        result["mean_LPIPS"] = sum(value["LPIPS"] for value in summaries.values())/3
        result["mean_latency_ms"] = sum(value["mean_latency_ms"] for value in summaries.values())/3
    save(args.output/"summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("Benchmark stopped:", error, file=sys.stderr)
        sys.exit(1)
