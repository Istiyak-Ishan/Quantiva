"""Cross-platform runtime unit tests for Windows, macOS, and Linux support."""
from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import settings
from app.core import hardware, model_studio
from app.core.hardware import HardwareInspector
from app.core.model_studio import ModelStudioService, _ollama_binary_candidates
from app.ingestion.ocr import OCRService, _bundled_tesseract_candidates
from app.providers import local_models


def _as_posix_set(paths: list[Path]) -> set[str]:
    """Normalize Path objects to rooted POSIX strings across host OSes."""
    normalized: set[str] = set()
    for p in paths:
        posix = p.as_posix()
        # Strip drive prefix if running on Windows with Path(os.sep, ...)
        if len(posix) >= 3 and posix[1] == ":" and posix[2] == "/":
            posix = posix[2:]
        normalized.add(posix)
    return normalized


class TestRequirementsCrossPlatform:
    def test_requirements_omits_hardcoded_cpu_extra_index_and_pins_torch(self) -> None:
        req_path = Path(__file__).resolve().parents[2] / "requirements.txt"
        raw_lines = req_path.read_text(encoding="utf-8").splitlines()
        active_lines = [
            line.strip()
            for line in raw_lines
            if line.strip() and not line.strip().startswith("#")
        ]
        comment_lines = [
            line.strip()
            for line in raw_lines
            if line.strip().startswith("#")
        ]

        assert not any(line.startswith("--extra-index-url") for line in active_lines)
        assert "torch==2.15.0" in active_lines
        assert any("https://download.pytorch.org/whl/cpu" in line for line in comment_lines)


class TestLocalModelsDataDir:
    def test_quantiva_data_dir_honors_configured_setting_first(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        custom_dir = tmp_path / "custom_quantiva_dir"
        monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", str(custom_dir))

        resolved = local_models.quantiva_data_dir()
        assert isinstance(resolved, Path)
        assert resolved == custom_dir

    def test_quantiva_data_dir_honors_env_when_setting_unset(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        env_dir = tmp_path / "env_quantiva_dir"
        monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", None)
        monkeypatch.setenv("QUANTIVA_DATA_DIR", str(env_dir))

        resolved = local_models.quantiva_data_dir()
        assert resolved == env_dir

    @pytest.mark.parametrize(
        ("mock_platform", "platform_dir"),
        [
            ("win32", "C:/Users/alice/AppData/Local/Quantiva"),
            ("darwin", "/Users/alice/Library/Application Support/Quantiva"),
            ("linux", "/home/alice/.local/share/Quantiva"),
        ],
    )
    def test_quantiva_data_dir_uses_platformdirs_fallback_across_oses(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_platform: str,
        platform_dir: str,
    ) -> None:
        monkeypatch.setattr(sys, "platform", mock_platform)
        monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", None)
        monkeypatch.delenv("QUANTIVA_DATA_DIR", raising=False)
        monkeypatch.setenv("LOCALAPPDATA", "C:/ShouldNotBeUsedDirectly")

        called_args: list[tuple[str, bool]] = []

        def _fake_user_data_dir(appname: str, appauthor: bool = True) -> str:
            called_args.append((appname, appauthor))
            return platform_dir

        monkeypatch.setattr(local_models.platformdirs, "user_data_dir", _fake_user_data_dir)

        resolved = local_models.quantiva_data_dir()
        assert isinstance(resolved, Path)
        assert resolved == Path(platform_dir)
        assert called_args == [("Quantiva", False)]


class TestCrossPlatformHardwareDetection:
    @pytest.mark.parametrize(
        ("mock_platform", "expected_flags"),
        [
            ("win32", 0x08000000),
            ("linux", 0),
            ("darwin", 0),
        ],
    )
    def test_nvidia_smi_creationflags_respects_platform(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_platform: str,
        expected_flags: int,
    ) -> None:
        monkeypatch.setattr(sys, "platform", mock_platform)
        monkeypatch.setattr(hardware.shutil, "which", lambda _: "/usr/bin/nvidia-smi")

        captured_kwargs: dict[str, object] = {}

        def _fake_run(
            cmd: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            captured_kwargs.update(kwargs)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="NVIDIA RTX 4070, 12288, 10240\n",
                stderr="",
            )

        monkeypatch.setattr(hardware.subprocess, "run", _fake_run)

        gpus = hardware._detect_gpus_nvidia_smi()
        assert len(gpus) == 1
        assert gpus[0].name == "NVIDIA RTX 4070"
        assert gpus[0].vram_total_mb == 12288
        assert captured_kwargs["creationflags"] == expected_flags

    def test_apple_silicon_16gb_with_mps_classified_as_powerful(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(hardware, "_detect_gpus_nvidia_smi", lambda: [])
        monkeypatch.setattr(hardware, "_detect_gpus_torch", lambda: [])
        monkeypatch.setattr(hardware, "_is_mps_available", lambda: True)
        monkeypatch.setattr(
            hardware.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=16 * 1024**3, available=12 * 1024**3),
        )

        inspector = HardwareInspector(data_dir=tmp_path)
        profile = inspector.detect()
        recommendation = inspector.recommend(profile)

        assert profile.has_gpu is True
        assert len(profile.gpus) == 1
        assert "MPS" in profile.gpus[0].name
        assert profile.gpus[0].vram_total_mb == 12288
        assert recommendation.tier == "powerful"

    def test_apple_silicon_8gb_without_torch_still_uses_unified_memory_balanced_tier(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(hardware, "_detect_gpus_nvidia_smi", lambda: [])
        monkeypatch.setattr(hardware, "_detect_gpus_torch", lambda: [])

        real_import = builtins.__import__

        def _no_torch_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "torch":
                raise ImportError("torch not installed")
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(builtins, "__import__", _no_torch_import)
        monkeypatch.setattr(
            hardware.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=8 * 1024**3, available=5 * 1024**3),
        )

        inspector = HardwareInspector(data_dir=tmp_path)
        profile = inspector.detect()
        recommendation = inspector.recommend(profile)

        assert profile.has_gpu is True
        assert profile.gpus[0].name == "Apple Silicon GPU (Unified Memory)"
        assert profile.gpus[0].vram_total_mb == 6144
        assert recommendation.tier == "balanced"

    @pytest.mark.parametrize(
        ("mock_platform", "mock_machine"),
        [
            ("darwin", "x86_64"),
            ("linux", "aarch64"),
            ("win32", "AMD64"),
        ],
    )
    def test_non_apple_silicon_does_not_report_apple_gpu(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_platform: str,
        mock_machine: str,
    ) -> None:
        monkeypatch.setattr(sys, "platform", mock_platform)
        monkeypatch.setattr(hardware.platform, "machine", lambda: mock_machine)

        assert hardware._detect_gpus_apple_silicon(ram_total_gb=16.0) == []


class TestCrossPlatformBinaryDiscovery:
    def test_ollama_candidates_per_platform(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Windows
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
        monkeypatch.setenv("ProgramFiles", str(tmp_path / "ProgramFiles"))
        win_candidates = _ollama_binary_candidates()
        assert (tmp_path / "LocalAppData" / "Programs" / "Ollama" / "ollama.exe") in win_candidates
        assert (tmp_path / "ProgramFiles" / "Ollama" / "ollama.exe") in win_candidates

        # macOS
        monkeypatch.setattr(sys, "platform", "darwin")
        mac_set = _as_posix_set(_ollama_binary_candidates())
        assert "/Applications/Ollama.app/Contents/Resources/ollama" in mac_set
        assert "/opt/homebrew/bin/ollama" in mac_set
        assert "/usr/local/bin/ollama" in mac_set
        assert not any(p.endswith("ollama.exe") for p in mac_set)

        # Linux
        monkeypatch.setattr(sys, "platform", "linux")
        linux_set = _as_posix_set(_ollama_binary_candidates())
        assert "/usr/local/bin/ollama" in linux_set
        assert "/usr/bin/ollama" in linux_set
        assert "/Applications/Ollama.app/Contents/Resources/ollama" not in linux_set

    @pytest.mark.asyncio
    async def test_detect_ollama_discovers_macos_app_bundle_binary(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        fake_manager = MagicMock()
        fake_manager.is_daemon_running = AsyncMock(return_value=False)
        monkeypatch.setattr(model_studio, "OllamaRuntimeManager", lambda base_url: fake_manager)
        monkeypatch.setattr(model_studio.shutil, "which", lambda _: None)

        def _fake_is_file(self: Path) -> bool:
            return "Ollama.app/Contents/Resources/ollama" in self.as_posix()

        monkeypatch.setattr(Path, "is_file", _fake_is_file)

        service = ModelStudioService(
            session_factory=MagicMock(),
            provider_registry=MagicMock(),
            credential_manager=MagicMock(),
        )
        result = await service.detect_ollama("http://127.0.0.1:11434")

        assert result.is_installed is True
        assert result.is_running is False
        assert result.binary_path is not None
        assert "Ollama.app" in Path(result.binary_path).as_posix()

    def test_tesseract_candidates_and_discovery_per_platform(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.delenv("QUANTIVA_TESSERACT_CMD", raising=False)
        monkeypatch.delenv("TESSERACT_CMD", raising=False)

        # Windows
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
        win_candidates = _bundled_tesseract_candidates()
        assert (
            tmp_path / "LocalAppData" / "Programs" / "Tesseract-OCR" / "tesseract.exe"
        ) in win_candidates

        # macOS
        monkeypatch.setattr(sys, "platform", "darwin")
        mac_set = _as_posix_set(_bundled_tesseract_candidates())
        assert "/opt/homebrew/bin/tesseract" in mac_set
        assert "/usr/local/bin/tesseract" in mac_set

        # Linux
        monkeypatch.setattr(sys, "platform", "linux")
        linux_set = _as_posix_set(_bundled_tesseract_candidates())
        assert "/usr/local/bin/tesseract" in linux_set
        assert "/usr/bin/tesseract" in linux_set

        # Verify OCRService._locate_tesseract finds /opt/homebrew/bin/tesseract on macOS
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("app.ingestion.ocr.shutil.which", lambda _: None)

        def _fake_tesseract_is_file(self: Path) -> bool:
            return self.as_posix().endswith("/opt/homebrew/bin/tesseract")

        monkeypatch.setattr(Path, "is_file", _fake_tesseract_is_file)
        monkeypatch.setattr(Path, "is_dir", lambda self: False)

        ocr_service = OCRService(enabled=True)
        located = ocr_service._locate_tesseract()
        assert located is not None
        assert Path(located).as_posix().endswith("/opt/homebrew/bin/tesseract")
