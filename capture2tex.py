#!/usr/bin/env python3

import io
import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

IMAGE_SIZE = 384
IMAGE_MEAN = 0.7931
IMAGE_STD = 0.1738

BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 2
MAX_LENGTH = 1024


def read_clipboard_image() -> Image.Image:
    result = subprocess.run(
        ["wl-paste", "--type", "image"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise SystemExit(message or "Wayland clipboard contains no image")

    try:
        with Image.open(io.BytesIO(result.stdout)) as image:
            return image.copy()
    except Exception as error:
        raise SystemExit(f"Cannot decode clipboard image: {error}") from error


def write_clipboard_text(text: str) -> None:
    subprocess.run(
        ["wl-copy", "--type", "text/plain;charset=utf-8"],
        input=text,
        text=True,
        check=True,
    )


def resize_like_image_js(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_width, target_height = size
    source = np.asarray(image, dtype=np.float64)
    source_height, source_width = source.shape

    x = np.arange(target_width) / (target_width / source_width) - 0.5
    y = np.arange(target_height) / (target_height / source_height) - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    x_weight = x - x0
    y_weight = y - y0

    x0 = np.clip(x0, 0, source_width - 1)
    x1 = np.clip(x1, 0, source_width - 1)
    y0 = np.clip(y0, 0, source_height - 1)
    y1 = np.clip(y1, 0, source_height - 1)

    upper = (
        source[y0[:, None], x0[None, :]] * (1 - x_weight)[None, :]
        + source[y0[:, None], x1[None, :]] * x_weight[None, :]
    )
    lower = (
        source[y1[:, None], x0[None, :]] * (1 - x_weight)[None, :]
        + source[y1[:, None], x1[None, :]] * x_weight[None, :]
    )
    resized = np.rint(
        upper * (1 - y_weight)[:, None] + lower * y_weight[:, None]
    ).astype(np.uint8)
    return Image.fromarray(resized)


def preprocess(image: Image.Image) -> np.ndarray:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    rgb = np.asarray(background.convert("RGB"), dtype=np.int32)
    gray = (
        rgb[:, :, 0] * 6966
        + rgb[:, :, 1] * 23436
        + rgb[:, :, 2] * 2366
    ) >> 15
    gray = gray.astype(np.uint8)
    image = Image.fromarray(gray)

    black_pixels = np.count_nonzero(gray < 200)
    if black_pixels >= gray.size - black_pixels:
        gray = 255 - gray
        image = Image.fromarray(gray)

    low = gray.min()
    high = gray.max()
    if high != low:
        normalized = (gray - low) / (high - low) * 255.0
        ys, xs = np.nonzero(normalized < 200)
        if xs.size:
            left = int(xs.min())
            top = int(ys.min())
            right = int(xs.max())
            bottom = int(ys.max())
            if right > left and bottom > top:
                image = image.crop((left, top, right, bottom))

    width, height = image.size
    scale = IMAGE_SIZE / min(width, height)
    resized_width = int(width * scale + 0.5)
    resized_height = int(height * scale + 0.5)
    if resized_width > IMAGE_SIZE or resized_height > IMAGE_SIZE:
        ratio = min(IMAGE_SIZE / resized_width, IMAGE_SIZE / resized_height)
        resized_width = int(resized_width * ratio + 0.5)
        resized_height = int(resized_height * ratio + 0.5)
    image = resize_like_image_js(image, (resized_width, resized_height))

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    canvas.paste(
        image,
        (
            (IMAGE_SIZE - image.width) // 2,
            (IMAGE_SIZE - image.height) // 2,
        ),
    )

    gray = np.asarray(canvas, dtype=np.float64) / 255.0
    pixels = np.repeat(gray[None, None, :, :], 3, axis=1)
    return np.ascontiguousarray((pixels - IMAGE_MEAN) / IMAGE_STD, dtype=np.float32)


def postprocess_latex(tokens: list[str]) -> str:
    replacements = {
        r"\infin": r"\infty",
        r"\rarr": r"\rightarrow",
        r"\larr": r"\leftarrow",
        r"\harr": r"\leftrightarrow",
        r"\Rarr": r"\Rightarrow",
        r"\Larr": r"\Leftarrow",
        r"\Harr": r"\Leftrightarrow",
        r"\darr": r"\downarrow",
        r"\uarr": r"\uparrow",
    }
    tokens = [replacements.get(token, token) for token in tokens]

    formatted = []
    for index, token in enumerate(tokens):
        formatted.append(token)
        if token == r"\\":
            formatted.append("\n")
        elif index + 1 < len(tokens):
            next_char = tokens[index + 1][0]
            if token.startswith("\\") and next_char.isascii() and next_char.isalnum():
                formatted.append(" ")

    return "".join(formatted).replace("~", "").replace(r"\!", "")


class FormulaRecognizer:
    def __init__(
        self,
        model_dir: Path,
        provider: str = "CUDAExecutionProvider",
        device_type: str = "cuda",
        device_id: int = 0,
    ) -> None:
        if provider == "CUDAExecutionProvider":
            ort.preload_dlls(cuda=False, cudnn=True, directory="")

        required_files = (
            "encoder_model.onnx",
            "decoder_model_merged.onnx",
            "tokenizer.json",
        )
        missing = [name for name in required_files if not (model_dir / name).is_file()]
        if missing:
            raise SystemExit(
                f"Missing model files: {', '.join(missing)}. Run ./download-model first."
            )

        available = ort.get_available_providers()
        if provider not in available:
            raise SystemExit(f"{provider} unavailable; installed providers: {available}")

        options = ort.SessionOptions()
        options.log_severity_level = 3
        if provider == "CUDAExecutionProvider":
            providers = [(provider, {"device_id": device_id, "use_tf32": 0})]
        else:
            providers = [provider]
        if provider != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")

        self.device_type = device_type
        self.device_id = device_id
        self.encoder = ort.InferenceSession(
            str(model_dir / "encoder_model.onnx"),
            sess_options=options,
            providers=providers,
        )
        self.decoder = ort.InferenceSession(
            str(model_dir / "decoder_model_merged.onnx"),
            sess_options=options,
            providers=providers,
        )
        with (model_dir / "tokenizer.json").open(encoding="utf-8") as file:
            tokenizer = json.load(file)
        self.tokens = {
            token_id: token
            for token, token_id in tokenizer["model"]["vocab"].items()
        }
        self.special_token_ids = {
            token["id"] for token in tokenizer["added_tokens"] if token["special"]
        }

        decoder_inputs = {item.name: item for item in self.decoder.get_inputs()}
        self.cache_input_names = [
            name for name in decoder_inputs if name.startswith("past_key_values.")
        ]
        self.self_cache_output_names = [
            item.name
            for item in self.decoder.get_outputs()
            if item.name.startswith("present.") and ".decoder." in item.name
        ]
        self.cross_cache_output_names = [
            item.name
            for item in self.decoder.get_outputs()
            if item.name.startswith("present.") and ".encoder." in item.name
        ]

        self.empty_cache = {}
        for name in self.cache_input_names:
            shape = decoder_inputs[name].shape
            empty = np.zeros(
                (1, int(shape[1]), 0, int(shape[3])),
                dtype=np.float32,
            )
            self.empty_cache[name] = self._to_device(empty)

        self.cache_branch = {
            False: self._to_device(np.asarray([False], dtype=np.bool_)),
            True: self._to_device(np.asarray([True], dtype=np.bool_)),
        }

    def _to_device(self, value: np.ndarray) -> ort.OrtValue:
        return ort.OrtValue.ortvalue_from_numpy(
            value,
            self.device_type,
            self.device_id,
        )

    def _encode(self, pixel_values: np.ndarray) -> ort.OrtValue:
        binding = self.encoder.io_binding()
        binding.bind_ortvalue_input("pixel_values", self._to_device(pixel_values))
        binding.bind_output(
            "last_hidden_state",
            device_type=self.device_type,
            device_id=self.device_id,
        )
        binding.synchronize_inputs()
        self.encoder.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return binding.get_outputs()[0]

    def _decode_step(
        self,
        token_id: int,
        encoder_hidden_states: ort.OrtValue,
        cache: dict[str, ort.OrtValue],
        first_step: bool,
    ) -> dict[str, ort.OrtValue]:
        binding = self.decoder.io_binding()
        binding.bind_ortvalue_input(
            "input_ids",
            self._to_device(np.asarray([[token_id]], dtype=np.int64)),
        )
        binding.bind_ortvalue_input("encoder_hidden_states", encoder_hidden_states)
        binding.bind_ortvalue_input("use_cache_branch", self.cache_branch[not first_step])
        for name, value in cache.items():
            binding.bind_ortvalue_input(name, value)

        output_names = ["logits", *self.self_cache_output_names]
        if first_step:
            output_names.extend(self.cross_cache_output_names)

        binding.bind_output("logits", device_type="cpu")
        for name in output_names[1:]:
            binding.bind_output(
                name,
                device_type=self.device_type,
                device_id=self.device_id,
            )

        binding.synchronize_inputs()
        self.decoder.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return dict(zip(output_names, binding.get_outputs()))

    def recognize(self, image: Image.Image) -> str:
        encoder_hidden_states = self._encode(preprocess(image))
        cache = dict(self.empty_cache)
        token_ids = [BOS_TOKEN_ID]

        for _ in range(MAX_LENGTH - 1):
            first_step = len(token_ids) == 1
            outputs = self._decode_step(
                token_ids[-1],
                encoder_hidden_states,
                cache,
                first_step,
            )

            if len(token_ids) == MAX_LENGTH - 1:
                next_token = EOS_TOKEN_ID
            else:
                logits = outputs["logits"].numpy()
                next_token = int(logits[0, -1].argmax())
            token_ids.append(next_token)

            for output_name in self.self_cache_output_names:
                input_name = output_name.replace("present.", "past_key_values.")
                cache[input_name] = outputs[output_name]
            if first_step:
                for output_name in self.cross_cache_output_names:
                    input_name = output_name.replace("present.", "past_key_values.")
                    cache[input_name] = outputs[output_name]

            if next_token == EOS_TOKEN_ID:
                break

        return postprocess_latex([
            self.tokens[token_id]
            for token_id in token_ids
            if token_id not in self.special_token_ids
        ])


def main() -> None:
    image = read_clipboard_image()
    latex = FormulaRecognizer(MODEL_DIR).recognize(image)
    if not latex:
        raise SystemExit("Model produced no LaTeX")
    write_clipboard_text(latex)
    print(latex)


if __name__ == "__main__":
    main()
