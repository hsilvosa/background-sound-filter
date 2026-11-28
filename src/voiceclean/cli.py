"""Command-line interface for voiceclean."""

from __future__ import annotations

import argparse
from pathlib import Path

from voiceclean.audio_io import ENGINE_CHOICES, process_wav_file, record_ab_test
from voiceclean.devices import print_devices_table
from voiceclean.eq import TONE_PROFILES
from voiceclean.live import run_live
from voiceclean.pipeline import PRESETS
from voiceclean.studio import STUDIO_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voiceclean",
        description="Supresor de ruido de voz en tiempo real (CPU-only, DeepFilterNet 3 + Studio Voice).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="Listar microfonos y salidas de audio.")
    p_dev.add_argument(
        "--all",
        action="store_true",
        help="Mostrar todas las APIs de PortAudio en lugar de solo WASAPI.",
    )

    p_rec = sub.add_parser(
        "record",
        help="Grabar una prueba corta y generar WAV original vs limpio para comparar.",
    )
    p_rec.add_argument("--input", default=None, help="ID o nombre parcial del microfono.")
    p_rec.add_argument("--output", default=None, help="ID o nombre parcial de salida para --play.")
    p_rec.add_argument("--seconds", type=float, default=12.0, help="Duracion en segundos (def: 12).")
    p_rec.add_argument(
        "--preset",
        choices=list(PRESETS),
        default="balanced",
        help="Preset de supresion (def: balanced).",
    )
    p_rec.add_argument(
        "--tone",
        choices=list(TONE_PROFILES),
        default="flat",
        help="Perfil de tono VocalEQ (def: flat).",
    )
    p_rec.add_argument(
        "--studio",
        choices=list(STUDIO_MODES),
        default="off",
        help="Modo de Voz de Estudio / broadcast (def: off).",
    )
    p_rec.add_argument(
        "--engine",
        choices=list(ENGINE_CHOICES),
        default="df3",
        help="Motor de limpieza/dereverb: df3, dpdfnet8 o dpdfnet2 (def: df3).",
    )
    p_rec.add_argument(
        "--leveler",
        action="store_true",
        help="Activar nivelador de voz transparente (~ -18 dBFS sin colorear).",
    )
    p_rec.add_argument(
        "--gpu",
        action="store_true",
        help="Usar DirectML GPU para DPDFNet cuando este disponible.",
    )
    p_rec.add_argument(
        "--all-presets",
        action="store_true",
        help="Generar los 3 presets (natural, balanced, strong) sobre la misma grabacion.",
    )
    p_rec.add_argument(
        "--compare-tones",
        action="store_true",
        help="Generar los 4 perfiles de tono (flat, podcast, clear, warm) sobre la misma grabacion.",
    )
    p_rec.add_argument(
        "--compare-studio",
        action="store_true",
        help="Comparar off vs modos neuronales GPU (off, neural, neural-full) sobre la misma grabacion.",
    )
    p_rec.add_argument(
        "--compare-engines",
        action="store_true",
        help="Comparar df3 vs dpdfnet8 HR (con y sin leveler) sobre la misma grabacion.",
    )
    p_rec.add_argument(
        "--play",
        action="store_true",
        help="Reproducir el audio original y los limpios al terminar.",
    )
    p_rec.add_argument(
        "--out-dir",
        type=Path,
        default=Path("recordings"),
        help="Carpeta donde guardar los WAV (def: recordings/).",
    )

    p_proc = sub.add_parser("process", help="Limpiar un archivo WAV existente.")
    p_proc.add_argument("input_wav", type=Path, help="Ruta al archivo WAV de entrada.")
    p_proc.add_argument("--output", type=Path, default=None, help="Ruta WAV de salida.")
    p_proc.add_argument(
        "--preset",
        choices=list(PRESETS),
        default="balanced",
        help="Preset de supresion (def: balanced).",
    )
    p_proc.add_argument(
        "--tone",
        choices=list(TONE_PROFILES),
        default="flat",
        help="Perfil de tono VocalEQ (def: flat).",
    )
    p_proc.add_argument(
        "--studio",
        choices=list(STUDIO_MODES),
        default="off",
        help="Modo de Voz de Estudio / broadcast (def: off).",
    )
    p_proc.add_argument(
        "--engine",
        choices=list(ENGINE_CHOICES),
        default="df3",
        help="Motor de limpieza/dereverb: df3, dpdfnet8 o dpdfnet2 (def: df3).",
    )
    p_proc.add_argument(
        "--leveler",
        action="store_true",
        help="Activar nivelador de voz transparente (~ -18 dBFS sin colorear).",
    )
    p_proc.add_argument(
        "--gpu",
        action="store_true",
        help="Usar DirectML GPU para DPDFNet cuando este disponible.",
    )

    p_live = sub.add_parser(
        "live",
        help="Procesar microfono en tiempo real hacia auriculares o VB-Cable.",
    )
    p_live.add_argument("--input", default=None, help="ID o nombre parcial del microfono.")
    p_live.add_argument("--output", default=None, help="ID o nombre parcial del dispositivo de salida.")
    p_live.add_argument(
        "--vbcable",
        action="store_true",
        help="Enviar el audio limpio automaticamente a VB-Cable ('CABLE Input').",
    )
    p_live.add_argument(
        "--preset",
        choices=list(PRESETS),
        default="balanced",
        help="Preset inicial de supresion (def: balanced).",
    )
    p_live.add_argument(
        "--tone",
        choices=list(TONE_PROFILES),
        default="flat",
        help="Perfil inicial de tono VocalEQ (def: flat).",
    )
    p_live.add_argument(
        "--studio",
        choices=list(STUDIO_MODES),
        default="off",
        help="Modo inicial de Voz de Estudio (def: off).",
    )
    p_live.add_argument(
        "--engine",
        choices=list(ENGINE_CHOICES),
        default="df3",
        help="Motor en vivo: df3, dpdfnet8 o dpdfnet2 (def: df3).",
    )
    p_live.add_argument(
        "--leveler",
        action="store_true",
        help="Activar nivelador de voz transparente en vivo.",
    )
    p_live.add_argument(
        "--gpu",
        action="store_true",
        help="Usar DirectML GPU para DPDFNet cuando este disponible.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "devices":
        print_devices_table(all_apis=args.all)
        return 0

    if args.command == "record":
        record_ab_test(
            input_spec=args.input,
            output_spec=args.output,
            seconds=args.seconds,
            preset=args.preset,
            tone=args.tone,
            studio=args.studio,
            engine=args.engine,
            leveler=args.leveler,
            gpu=args.gpu,
            all_presets=args.all_presets,
            compare_tones=args.compare_tones,
            compare_studio=args.compare_studio,
            compare_engines=args.compare_engines,
            play=args.play,
            out_dir=args.out_dir,
        )
        return 0

    if args.command == "process":
        dst, stats = process_wav_file(
            input_path=args.input_wav,
            output_path=args.output,
            preset=args.preset,
            tone=args.tone,
            studio=args.studio,
            engine=args.engine,
            leveler=args.leveler,
            gpu=args.gpu,
        )
        print(
            f"Guardado: {dst} | avg {stats['avg_ms']:.2f} ms/frame | "
            f"RTF {stats['rtf']:.3f}"
        )
        return 0

    if args.command == "live":
        run_live(
            input_spec=args.input,
            output_spec=args.output,
            vbcable=args.vbcable,
            preset=args.preset,
            tone=args.tone,
            studio=args.studio,
            engine=args.engine,
            leveler=args.leveler,
            gpu=args.gpu,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
