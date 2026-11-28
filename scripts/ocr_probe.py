"""Measure optional OCR engines without changing runtime detectors or actuating.

Corpus: a YAML list of {id, kind, frame, roi: [x,y,w,h], expected}; frame paths
are relative to the repository root. See subcommand --help for the other inputs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


@dataclass(frozen=True)
class CorpusEntry:
    id: str
    kind: str
    frame: Path
    roi: tuple[int, int, int, int]
    expected: str


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def normalized_distance(a: str, b: str) -> float:
    length = max(len(a), len(b))
    return levenshtein(a, b) / length if length else 0.0


def percentile(values: list[float], percent: float) -> float:
    if not values or not 0 <= percent <= 100:
        raise ValueError("percentile requires nonempty values and a percentage from 0 to 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def validate_roi(value: Any) -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
        not isinstance(v, int) or isinstance(v, bool) for v in value
    ):
        raise ValueError("ROI must be [x, y, w, h] with four integers")
    x, y, w, h = value
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError("ROI must have non-negative origin and positive size")
    return x, y, w, h


def load_corpus(path: Path, repo_root: Path = REPO_ROOT) -> list[CorpusEntry]:
    with path.open(encoding="utf-8-sig") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("corpus must be a non-empty list")
    entries = []
    seen: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"corpus entry {index} must be a mapping")
        for key in ("id", "kind", "frame", "roi", "expected"):
            if key not in item:
                raise ValueError(f"corpus entry {index} missing required key '{key}'")
        if any(not isinstance(item[k], str) or not item[k] for k in ("id", "kind", "frame")):
            raise ValueError(f"corpus entry {index} id, kind and frame must be non-empty strings")
        if not isinstance(item["expected"], str):
            raise ValueError(f"corpus entry {index} expected must be a string")
        if item["id"] in seen:
            raise ValueError(f"duplicate corpus id '{item['id']}'")
        seen.add(item["id"])
        frame_path = Path(item["frame"])
        if frame_path.is_absolute():
            raise ValueError(f"corpus entry {index} frame must be relative to repo root")
        frame = (repo_root / frame_path).resolve()
        if not frame.is_relative_to(repo_root.resolve()):
            raise ValueError(f"corpus entry {index} frame must stay within repo root")
        if not frame.is_file():
            raise ValueError(f"corpus entry {index} frame file not found: {frame}")
        entries.append(CorpusEntry(item["id"], item["kind"], frame, validate_roi(item["roi"]), item["expected"]))
    return entries


def crop(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("frame must be a BGR image")
    if y + h > image.shape[0] or x + w > image.shape[1]:
        raise ValueError(f"ROI {roi} exceeds frame dimensions {image.shape}")
    return image[y:y + h, x:x + w]


def preprocess(image: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray3 = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    red3 = cv2.resize(image[:, :, 2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return {
        "raw": image.copy(),
        "gray": gray,
        "gray_2x": gray2,
        "gray_3x_otsu": cv2.threshold(gray3, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
        "red_3x_otsu": cv2.threshold(red3, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
    }


class OCRAdapter:
    name = ""
    install = ""
    gpu = False

    def available(self) -> tuple[bool, str]:
        raise NotImplementedError

    def load(self) -> None:
        raise NotImplementedError

    def read(self, image_bgr: np.ndarray) -> str:
        raise NotImplementedError

    def availability_message(self) -> str:
        try:
            available, reason = self.available()
        except Exception as exc:
            available, reason = False, f"{type(exc).__name__}: {exc}"
        if available:
            return f"available: {reason}"
        return f"unavailable: {reason} (install: {self.install})"


class TesseractAdapter(OCRAdapter):
    name = "tesseract"
    install = "python -m pip install pytesseract; install Tesseract binary separately and add it to PATH"

    def available(self) -> tuple[bool, str]:
        binary = shutil.which("tesseract")
        try:
            importlib.import_module("pytesseract")
        except (ImportError, OSError) as exc:
            return False, f"pytesseract: {exc}; tesseract binary: {binary or 'not found'}"
        return (binary is not None, f"tesseract binary: {binary or 'not found'}")

    def load(self) -> None:
        self.module = importlib.import_module("pytesseract")

    def read(self, image_bgr: np.ndarray) -> str:
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr.ndim == 3 else image_bgr
        return self.module.image_to_string(image).strip()


class RapidOCRAdapter(OCRAdapter):
    def __init__(self, gpu: bool) -> None:
        self.gpu = gpu
        self.name = "rapidocr_gpu" if gpu else "rapidocr_cpu"
        self.install = "python -m pip install rapidocr_onnxruntime" + (" onnxruntime-gpu" if gpu else "")

    def available(self) -> tuple[bool, str]:
        try:
            importlib.import_module("rapidocr_onnxruntime")
            ort = importlib.import_module("onnxruntime")
        except (ImportError, OSError) as exc:
            return False, str(exc)
        providers = ort.get_available_providers()
        if self.gpu and "CUDAExecutionProvider" not in providers:
            return False, f"CUDAExecutionProvider unavailable; providers: {providers}"
        return True, f"ONNX Runtime providers: {providers}"

    def load(self) -> None:
        module = importlib.import_module("rapidocr_onnxruntime")
        self.engine = module.RapidOCR(det_use_cuda=self.gpu, cls_use_cuda=self.gpu, rec_use_cuda=self.gpu)
        if self.gpu:
            self._verify_cuda()

    def _verify_cuda(self) -> None:
        for name in ("text_det", "text_cls", "text_rec"):
            component = getattr(self.engine, name)
            session = getattr(getattr(component, "infer"), "session")
            providers = session.get_providers()
            if not providers or providers[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"{name} fell back to CPU; active providers: {providers}")

    def read(self, image_bgr: np.ndarray) -> str:
        image = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR) if image_bgr.ndim == 2 else image_bgr
        result, _ = self.engine(image)
        if self.gpu:
            self._verify_cuda()
        return "\n".join(str(row[1]) for row in result) if result is not None else ""


class EasyOCRAdapter(OCRAdapter):
    name = "easyocr_gpu"
    install = "python -m pip install easyocr"
    gpu = True

    def available(self) -> tuple[bool, str]:
        try:
            importlib.import_module("easyocr")
            torch = importlib.import_module("torch")
        except (ImportError, OSError) as exc:
            return False, str(exc)
        if not torch.cuda.is_available():
            return False, "torch CUDA unavailable"
        return True, "torch CUDA available"

    def load(self) -> None:
        self.engine = importlib.import_module("easyocr").Reader(["en"], gpu=True)
        if not str(self.engine.device).startswith("cuda"):
            raise RuntimeError(f"EasyOCR did not select CUDA: {self.engine.device}")

    def read(self, image_bgr: np.ndarray) -> str:
        return "\n".join(self.engine.readtext(image_bgr, detail=0))


class WindowsOCRAdapter(OCRAdapter):
    name = "windows"
    install = "python -m pip install winsdk (or winrt-Windows.Media.Ocr winrt-Windows.Graphics.Imaging winrt-Windows.Storage.Streams)"

    def available(self) -> tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Windows OCR requires Windows"
        errors = []
        for prefix in ("winsdk", "winrt"):
            try:
                module = importlib.import_module(prefix + ".windows.media.ocr")
                imaging = importlib.import_module(prefix + ".windows.graphics.imaging")
                streams = importlib.import_module(prefix + ".windows.storage.streams")
                engine = module.OcrEngine.try_create_from_user_profile_languages()
                if engine is None:
                    errors.append(f"{prefix}: no OCR language available")
                    continue
                self.engine, self.imaging, self.streams = engine, imaging, streams
                return True, f"{prefix}; user-profile OCR language available"
            except (ImportError, OSError, RuntimeError) as exc:
                errors.append(f"{prefix}: {exc}")
        return False, "; ".join(errors)

    def load(self) -> None:
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)

    def read(self, image_bgr: np.ndarray) -> str:
        rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGBA if image_bgr.ndim == 3 else cv2.COLOR_GRAY2RGBA)
        writer = self.streams.DataWriter()
        writer.write_bytes(rgba.tobytes())
        bitmap = self.imaging.SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), self.imaging.BitmapPixelFormat.RGBA8, rgba.shape[1], rgba.shape[0]
        )

        async def recognize() -> str:
            result = await self.engine.recognize_async(bitmap)
            return result.text.strip()

        return asyncio.run(recognize())


def engines() -> list[OCRAdapter]:
    return [TesseractAdapter(), RapidOCRAdapter(False), RapidOCRAdapter(True), EasyOCRAdapter(), WindowsOCRAdapter()]


def engine_status(adapter: OCRAdapter) -> bool:
    message = adapter.availability_message()
    print(f"{adapter.name}: {message}")
    return message.startswith("available:")


def read_frame(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image: {path}")
    return image


def accuracy(corpus: Path) -> None:
    entries = load_corpus(corpus)
    samples = [(entry, preprocess(crop(read_frame(entry.frame), entry.roi))) for entry in entries]
    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    engine_info: list[dict[str, Any]] = []
    for adapter in engines():
        if not engine_status(adapter):
            engine_info.append({"engine": adapter.name, "status": adapter.availability_message()})
            continue
        init_start = time.perf_counter()
        try:
            adapter.load()
        except Exception as exc:
            message = f"unavailable: initialization failed: {type(exc).__name__}: {exc} (install: {adapter.install})"
            print(f"{adapter.name}: {message}")
            engine_info.append({"engine": adapter.name, "status": message})
            if hasattr(adapter, "engine"):
                del adapter.engine
            gc.collect()
            continue
        init_ms = (time.perf_counter() - init_start) * 1000
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        first = True
        for entry, variants in samples:
            for variant, image in variants.items():
                start = time.perf_counter()
                try:
                    text = adapter.read(image)
                    error = None
                except Exception as exc:
                    text, error = None, f"{type(exc).__name__}: {exc}"
                    print(f"{adapter.name} {entry.id} {variant}: ERROR {error}")
                elapsed = (time.perf_counter() - start) * 1000
                row = {"engine": adapter.name, "id": entry.id, "kind": entry.kind, "variant": variant,
                       "expected": entry.expected, "text": text, "error": error, "latency_ms": elapsed,
                       "cold": first, "exact": text == entry.expected if error is None else None,
                       "distance": normalized_distance(text, entry.expected) if text is not None else None}
                if first:
                    print(f"{adapter.name}: initialization {init_ms:.1f} ms; cold first read {elapsed:.1f} ms")
                    first = False
                records.append(row)
                groups[(entry.kind, variant)].append(row)
        for (kind, variant), rows in groups.items():
            successes = [r for r in rows if r["error"] is None]
            times = [r["latency_ms"] for r in successes if not r["cold"]]
            all_times = [r["latency_ms"] for r in successes]
            summary = {"engine": adapter.name, "kind": kind, "variant": variant,
                       "samples": len(rows), "errors": len(rows) - len(successes),
                       "exact_rate": sum(r["exact"] for r in successes) / len(successes) if successes else None,
                       "mean_distance": sum(r["distance"] for r in successes) / len(successes) if successes else None,
                       "p50_ms": percentile(all_times, 50) if all_times else None,
                       "p95_ms": percentile(all_times, 95) if all_times else None,
                       "warm_p50_ms": percentile(times, 50) if times else None,
                       "warm_p95_ms": percentile(times, 95) if times else None}
            summaries.append(summary)
        engine_info.append({"engine": adapter.name, "status": "available", "initialization_ms": init_ms})
        if hasattr(adapter, "engine"):
            del adapter.engine
        gc.collect()
    print("\nRates and distance use successful reads; latency p50/p95 includes cold, warm columns exclude it.")
    print("engine          kind             variant          n errors exact    mean_dist p50_ms p95_ms warm_p50_ms warm_p95_ms")
    for row in summaries:
        def display(value: float | None) -> str:
            return f"{value:.3f}" if value is not None else "n/a"
        print(f"{row['engine']:<15} {row['kind']:<16} {row['variant']:<16} "
              f"{row['samples']:>2} {row['errors']:>6} {display(row['exact_rate']):>7} "
              f"{display(row['mean_distance']):>9} {display(row['p50_ms']):>6} {display(row['p95_ms']):>6} "
              f"{display(row['warm_p50_ms']):>11} {display(row['warm_p95_ms']):>11}")
    output = REPO_ROOT / "ocr_probe_results"
    output.mkdir(exist_ok=True)
    payload = {"corpus": str(corpus), "engines": engine_info, "summary": summaries, "records": records}
    stem = f"accuracy_{time.time_ns()}"
    json_path = output / f"{stem}.json"
    summary_path = output / f"{stem}.csv"
    samples_path = output / f"{stem}_samples.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        fields = ["engine", "kind", "variant", "samples", "errors", "exact_rate", "mean_distance", "p50_ms", "p95_ms", "warm_p50_ms", "warm_p95_ms"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    with samples_path.open("w", newline="", encoding="utf-8") as file:
        fields = ["engine", "id", "kind", "variant", "expected", "text", "error", "latency_ms", "cold", "exact", "distance"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {json_path}, {summary_path} and {samples_path}")


def load_yolo() -> tuple[Any, dict[str, Any]]:
    from d4_bot.capture import load_hardware_config
    from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
    config_dir = REPO_ROOT / "configs"
    season = str(load_hardware_config(config_dir)["active_season"])
    overrides = load_season_overrides(config_dir, season)
    cfg = yaml.safe_load((config_dir / "detectors" / "nav_arrow.yaml").read_text(encoding="utf-8"))
    cfg.update(overrides.get("detectors", {}).get("nav_arrow", overrides.get("nav_arrow", {})))
    detectors = build_detectors(config_dir / "detectors", load_rois(config_dir / "rois.yaml"), overrides)
    detector = detectors["nav_arrow"]
    print(f"YOLO config: weights={cfg['weights']} device={cfg.get('device', 'cuda')} "
          f"resolved_device={detector._device} cadence={detector._cadence}; input size is backend default")
    return detector, cfg


def effective_input_size(detector: Any) -> str:
    if detector._backend == "yolov5":
        signature = inspect.signature(detector._legacy_model.forward)
        parameter = signature.parameters.get("size")
        return str(parameter.default) if parameter and parameter.default is not inspect.Parameter.empty else "unknown"
    predictor = getattr(detector._model, "predictor", None)
    args = getattr(predictor, "args", None)
    return str(getattr(args, "imgsz", "unknown"))


def memory(label: str) -> int:
    import torch
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f"{label}: torch GPU total={total / 1048576:.1f} MB used={(total-free) / 1048576:.1f} MB free={free / 1048576:.1f} MB")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True,
        )
        print(f"  nvidia-smi (index, name, total/used/free MiB): {result.stdout.strip()}")
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"  nvidia-smi unavailable: {exc}")
    return total - free


def vram(frame_path: Path) -> None:
    import torch
    from framework.interfaces import StampedFrame
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot measure YOLO GPU VRAM")
    image = read_frame(frame_path)
    before = memory("baseline before YOLO load")
    detector, _ = load_yolo()
    if not str(detector._device).startswith("cuda"):
        raise RuntimeError(f"YOLO is not running on CUDA: {detector._device}")
    memory("after YOLO load")
    inference_times = []
    for i in range(50):
        start = time.perf_counter()
        detector.update(StampedFrame(i * detector._cadence, 0.0, image))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if i == 0:
            print(f"YOLO cold inference: {elapsed:.1f} ms")
        else:
            inference_times.append(elapsed)
    print(f"YOLO warm p50={percentile(inference_times, 50):.1f} ms p95={percentile(inference_times, 95):.1f} ms")
    print(f"YOLO effective backend input size: {effective_input_size(detector)}; 50 actual inferences completed")
    after_yolo = memory("after YOLO inference")
    sample = crop(image, (660, 10, 600, 80))
    for adapter in engines():
        available = engine_status(adapter)
        if not adapter.gpu:
            print(f"{adapter.name}: 0 MB VRAM (CPU-only)")
        if not available:
            continue
        if not adapter.gpu:
            continue
        try:
            initial = memory(f"{adapter.name} before load")
            adapter.load()
            loaded = memory(f"{adapter.name} after load")
            start = time.perf_counter()
            adapter.read(sample)
            torch.cuda.synchronize()
            print(f"{adapter.name}: cold read {(time.perf_counter()-start)*1000:.1f} ms")
            start = time.perf_counter()
            adapter.read(sample)
            torch.cuda.synchronize()
            print(f"{adapter.name}: warm read {(time.perf_counter()-start)*1000:.1f} ms")
            used = memory(f"{adapter.name} after inference")
            print(f"{adapter.name}: load delta={(loaded-initial)/1048576:.1f} MB; inference delta={(used-initial)/1048576:.1f} MB")
        except Exception as exc:
            print(f"{adapter.name}: unavailable: {type(exc).__name__}: {exc} (install: {adapter.install})")
        finally:
            if hasattr(adapter, "engine"):
                del adapter.engine
            gc.collect()
            torch.cuda.empty_cache()
    print(f"YOLO net VRAM after inference relative to baseline: {(after_yolo-before)/1048576:.1f} MB")
    region, _ = detector._crop_for_model(image)
    torch.cuda.reset_peak_memory_stats()
    if detector._backend == "yolov5":
        detector._legacy_model(region, size=1280)
    else:
        detector._model.predict(source=region, conf=detector._confidence_threshold, verbose=False,
                                device=detector._device, imgsz=1280)
    memory("hypothetical 1280 (probe only; not configured runtime)")
    print(f"  hypothetical 1280 torch peak allocated={torch.cuda.max_memory_allocated() / 1048576:.1f} MB")


def run_loop(detector: Any, paths: list[Path], seconds: float, adapter: OCRAdapter | None,
             every_ms: float, roi: tuple[int, int, int, int]) -> None:
    from framework.interfaces import StampedFrame
    start = time.perf_counter()
    window_start = start
    window_count = 0
    next_frame = start
    next_ocr = start
    frame_times = []
    processing_times = []
    ocr_times = []
    previous_tick: float | None = None
    cold = True
    frame_id = 0
    while True:
        now = time.perf_counter()
        if now - start >= seconds:
            break
        if now < next_frame:
            time.sleep(next_frame - now)
        tick = time.perf_counter()
        if previous_tick is not None:
            frame_times.append((tick - previous_tick) * 1000)
        previous_tick = tick
        image = read_frame(paths[frame_id % len(paths)])
        detector.update(StampedFrame(frame_id, tick, image))
        if adapter is not None and tick >= next_ocr:
            ocr_start = time.perf_counter()
            text = adapter.read(crop(image, roi))
            ocr_elapsed = (time.perf_counter()-ocr_start)*1000
            print(f"OCR {'cold' if cold else 'warm'} frame={frame_id} latency_ms={ocr_elapsed:.1f} text={text!r}")
            if not cold:
                ocr_times.append(ocr_elapsed)
            cold = False
            next_ocr = tick + every_ms / 1000
        end = time.perf_counter()
        processing_times.append((end - tick) * 1000)
        frame_id += 1
        window_count += 1
        if end - window_start >= 5:
            fps = window_count / (end - window_start)
            print(f"5s window: {fps:.2f} fps ({'below' if fps < 45 else 'at/above'} 45 fps escalation trigger)")
            window_start, window_count = end, 0
        next_frame = max(next_frame + 1 / 60, end)
    elapsed = time.perf_counter() - start
    if window_count:
        window_elapsed = time.perf_counter() - window_start
        window_fps = window_count / window_elapsed
        print(f"partial window {window_elapsed:.2f}s: {window_fps:.2f} fps "
              f"({'below' if window_fps < 45 else 'at/above'} 45 fps escalation trigger)")
    if not frame_times:
        raise ValueError("measurement requires at least two frames to calculate frame-time p95")
    print(f"total={frame_id} frames, {frame_id / elapsed:.2f} fps, frame interval p95={percentile(frame_times, 95):.2f} ms, "
          f"processing p95={percentile(processing_times, 95):.2f} ms")
    if ocr_times:
        print(f"warm OCR p50={percentile(ocr_times, 50):.2f} ms p95={percentile(ocr_times, 95):.2f} ms")
    elif adapter is not None:
        print("warm OCR latency unavailable: fewer than two OCR reads")


def combined(frames_dir: Path, seconds: float, every_ms: float, engine_name: str,
             roi: tuple[int, int, int, int]) -> None:
    if not math.isfinite(seconds) or not math.isfinite(every_ms) or seconds <= 0 or every_ms <= 0:
        raise ValueError("seconds and ocr-every-ms must be finite and positive")
    if (frames_dir / "frames").is_dir():
        frames_dir = frames_dir / "frames"
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        raise ValueError(f"no image frames in {frames_dir}")
    adapter = next(adapter for adapter in engines() if adapter.name == engine_name)
    if not engine_status(adapter):
        return
    try:
        init_start = time.perf_counter()
        adapter.load()
    except Exception as exc:
        print(f"{adapter.name}: unavailable: {type(exc).__name__}: {exc} (install: {adapter.install})")
        return
    print(f"{adapter.name} initialization: {(time.perf_counter()-init_start)*1000:.1f} ms")
    detector, _ = load_yolo()
    from framework.interfaces import StampedFrame
    image = read_frame(paths[0])
    crop(image, roi)
    for i in range(2):
        start = time.perf_counter()
        detector.update(StampedFrame(i * detector._cadence, 0.0, image))
        print(f"YOLO {'cold' if i == 0 else 'warm'} inference: {(time.perf_counter()-start)*1000:.1f} ms")
    print("Replay from disk excludes capture overhead; only the relative FPS difference is meaningful.")
    print(f"OCR ROI {roi} is a load-test sample, not a validated ROI.")
    print("Any OCR result is at least 3 frames old when read (capture lag; actions require 3 more frames).")
    print("OCR off:")
    run_loop(detector, paths, seconds, None, every_ms, roi)
    print(f"YOLO effective backend input size: {effective_input_size(detector)}")
    print("OCR on:")
    run_loop(detector, paths, seconds, adapter, every_ms, roi)


def parse_roi(value: str) -> tuple[int, int, int, int]:
    try:
        return validate_roi([int(part.strip()) for part in value.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone OCR accuracy and synchronous-loop measurement")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("engines")
    vram_parser = sub.add_parser("vram")
    vram_parser.add_argument("--frame", type=Path, default=REPO_ROOT / "frames" / "census" / "town_idle" / "frames" / "frame_00000006.jpg")
    accuracy_parser = sub.add_parser("accuracy")
    accuracy_parser.add_argument("--corpus", type=Path, required=True)
    combined_parser = sub.add_parser("combined")
    combined_parser.add_argument("--frames-dir", type=Path, required=True)
    combined_parser.add_argument("--seconds", type=float, required=True)
    combined_parser.add_argument("--ocr-every-ms", type=float, required=True)
    combined_parser.add_argument("--engine", choices=[a.name for a in engines()], required=True)
    combined_parser.add_argument("--roi", type=parse_roi, default=(660, 10, 600, 80), help="x,y,w,h; default is an unvalidated 1920x1080 load-test ROI")
    args = parser.parse_args()
    if args.command == "accuracy":
        args.corpus = args.corpus.resolve()
    elif args.command == "vram":
        args.frame = args.frame.resolve()
    elif args.command == "combined":
        args.frames_dir = args.frames_dir.resolve()
    os.chdir(REPO_ROOT)
    print("OCR measurements only; no actions. Capture lag makes OCR results at least 3 frames old.")
    if args.command == "engines":
        for adapter in engines():
            engine_status(adapter)
    elif args.command == "vram":
        vram(args.frame)
    elif args.command == "accuracy":
        accuracy(args.corpus)
    else:
        combined(args.frames_dir, args.seconds, args.ocr_every_ms, args.engine, args.roi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
