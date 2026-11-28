"""Windows WASAPI-first audio device discovery and resolution."""

from __future__ import annotations

from typing import Any

import sounddevice as sd

VBCABLE_DOWNLOAD_URL = "https://vb-audio.com/Cable/"


def get_wasapi_hostapi_index() -> int | None:
    """Return the PortAudio host API index for Windows WASAPI if present."""
    for idx, api in enumerate(sd.query_hostapis()):
        if "wasapi" in str(api.get("name", "")).lower():
            return idx
    return None


def _is_vbcable_name(name: str) -> bool:
    low = name.lower()
    return ("vb-audio" in low) or ("cable input" in low) or ("cable output" in low)


def list_audio_devices(all_apis: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(input_devices, output_devices)`` enriched with metadata."""
    hostapis = list(sd.query_hostapis())
    wasapi_idx = get_wasapi_hostapi_index()

    default_in = sd.default.device[0]
    default_out = sd.default.device[1]
    if wasapi_idx is not None and not all_apis:
        default_in = int(hostapis[wasapi_idx]["default_input_device"])
        default_out = int(hostapis[wasapi_idx]["default_output_device"])

    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []

    for idx, dev in enumerate(sd.query_devices()):
        ha_idx = int(dev["hostapi"])
        if not all_apis and wasapi_idx is not None and ha_idx != wasapi_idx:
            continue

        name = str(dev["name"])
        ha_name = str(hostapis[ha_idx]["name"])
        base = {
            "id": idx,
            "name": name,
            "hostapi": ha_name,
            "hostapi_index": ha_idx,
            "default_samplerate": int(dev["default_samplerate"]),
            "is_vbcable": _is_vbcable_name(name),
            "is_nvidia": "nvidia" in name.lower(),
        }

        if int(dev["max_input_channels"]) > 0:
            inputs.append(
                {
                    **base,
                    "channels": int(dev["max_input_channels"]),
                    "is_default": idx == default_in,
                }
            )
        if int(dev["max_output_channels"]) > 0:
            outputs.append(
                {
                    **base,
                    "channels": int(dev["max_output_channels"]),
                    "is_default": idx == default_out,
                }
            )

    return inputs, outputs


def _resolve_device(
    spec: str | int | None,
    direction: str,
    prefer_vbcable: bool = False,
) -> int:
    is_input = direction == "input"
    ch_key = "max_input_channels" if is_input else "max_output_channels"
    hostapis = list(sd.query_hostapis())
    wasapi_idx = get_wasapi_hostapi_index()
    all_devs = list(sd.query_devices())

    if prefer_vbcable and spec is None and not is_input:
        preferred = _find_by_substring(all_devs, "cable input", ch_key, wasapi_idx)
        if preferred is None:
            preferred = _find_by_substring(all_devs, "vb-audio", ch_key, wasapi_idx)
        if preferred is None:
            raise RuntimeError(
                "No se detecto VB-Cable ('CABLE Input'). "
                f"Instalalo desde {VBCABLE_DOWNLOAD_URL} y reinicia la terminal."
            )
        return preferred

    if spec is None:
        if wasapi_idx is not None:
            key = "default_input_device" if is_input else "default_output_device"
            idx = int(hostapis[wasapi_idx][key])
            if idx >= 0:
                return idx
        fallback = int(sd.default.device[0 if is_input else 1])
        if fallback < 0:
            raise RuntimeError(f"No default {direction} audio device found")
        return fallback

    if isinstance(spec, int) or (isinstance(spec, str) and spec.strip().isdigit()):
        idx = int(spec)
        if idx < 0 or idx >= len(all_devs):
            raise ValueError(f"Audio device index {idx} out of range (0..{len(all_devs) - 1})")
        if int(all_devs[idx][ch_key]) <= 0:
            raise ValueError(
                f"Device [{idx}] '{all_devs[idx]['name']}' does not support {direction}"
            )
        return idx

    match = _find_by_substring(all_devs, str(spec), ch_key, wasapi_idx)
    if match is None:
        raise ValueError(
            f"No {direction} audio device matching '{spec}'. "
            "Run 'voiceclean devices' to see available IDs."
        )
    return match


def _find_by_substring(
    all_devs: list[Any],
    query: str,
    ch_key: str,
    wasapi_idx: int | None,
) -> int | None:
    needle = query.strip().lower()
    wasapi_matches: list[int] = []
    other_matches: list[int] = []

    for idx, dev in enumerate(all_devs):
        if int(dev[ch_key]) <= 0:
            continue
        if needle in str(dev["name"]).lower():
            if wasapi_idx is not None and int(dev["hostapi"]) == wasapi_idx:
                wasapi_matches.append(idx)
            else:
                other_matches.append(idx)

    if wasapi_matches:
        return wasapi_matches[0]
    if other_matches:
        return other_matches[0]
    return None


def resolve_input_device(spec: str | int | None = None) -> int:
    """Resolve an input microphone device by ID, substring, or WASAPI default."""
    return _resolve_device(spec, direction="input")


def resolve_output_device(spec: str | int | None = None, prefer_vbcable: bool = False) -> int:
    """Resolve an output device by ID, substring, VB-Cable auto-detect, or default."""
    return _resolve_device(spec, direction="output", prefer_vbcable=prefer_vbcable)


def get_device_info(device_id: int) -> dict[str, Any]:
    """Return PortAudio device dictionary enriched with host API name."""
    dev = dict(sd.query_devices(device_id))
    hostapis = list(sd.query_hostapis())
    dev["id"] = device_id
    dev["hostapi_name"] = str(hostapis[int(dev["hostapi"])]["name"])
    return dev


def print_devices_table(all_apis: bool = False) -> None:
    """Print available input and output audio devices cleanly."""
    inputs, outputs = list_audio_devices(all_apis=all_apis)
    scope = "todas las APIs" if all_apis else "Windows WASAPI (usa --all para ver todas)"

    print(f"\n=== Dispositivos de audio ({scope}) ===")
    _print_section("MICROFONOS (Entrada)", inputs)
    _print_section("SALIDAS / ALTAVOCES / CABLE VIRTUAL", outputs)

    has_vbcable = any(d["is_vbcable"] for d in outputs)
    if has_vbcable:
        print("\n[OK] VB-Cable detectado: puedes usar 'voiceclean live --vbcable'.")
    else:
        print(
            "\n[INFO] VB-Cable no detectado todavia (necesario solo para enviar el micro limpio\n"
            f"       a Discord/OBS/juegos). Descarga gratuita: {VBCABLE_DOWNLOAD_URL}"
        )


def _print_section(title: str, devices: list[dict[str, Any]]) -> None:
    print(f"\n{title}:")
    if not devices:
        print("  (ninguno)")
        return
    for d in devices:
        tags: list[str] = []
        if d["is_default"]:
            tags.append("DEFAULT")
        if d["is_vbcable"]:
            tags.append("VB-CABLE")
        if d["is_nvidia"]:
            tags.append("NVIDIA")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        print(
            f"  [{d['id']:>2}] {d['name']} "
            f"({d['channels']} ch, {d['default_samplerate']} Hz, {d['hostapi']}){tag_str}"
        )
