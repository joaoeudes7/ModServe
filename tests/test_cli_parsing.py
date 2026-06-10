import pytest

from src.cli import (
    GPU_CLASS_MAP,
    GPU_TIERS,
    check_gpu_fit,
    fmt,
    gpu_url_name,
    make_url,
    parse_duration,
    recommend_gpu,
)


class TestParseDuration:
    def test_seconds(self):
        assert parse_duration("30s") == 30

    def test_minutes(self):
        assert parse_duration("5m") == 300

    def test_hours(self):
        assert parse_duration("2h") == 7200

    def test_days(self):
        assert parse_duration("1d") == 86400

    def test_plain_int(self):
        assert parse_duration("3600") == 3600

    def test_strip(self):
        assert parse_duration("  1h  ") == 3600

    def test_case_insensitive(self):
        assert parse_duration("1H") == 3600


class TestFmt:
    def test_zero(self):
        assert fmt(0) == "00:00:00"

    def test_hms(self):
        assert fmt(3661) == "01:01:01"

    def test_seconds_only(self):
        assert fmt(59) == "00:00:59"

    def test_hours_only(self):
        assert fmt(7200) == "02:00:00"


class TestGpuUrlName:
    def test_known_gpu_default_engine(self):
        assert gpu_url_name("T4") == "t4_vllm"

    def test_known_gpu_with_hyphen(self):
        assert gpu_url_name("A100-80GB") == "a100_80gb_vllm"

    def test_unknown_gpu(self):
        assert gpu_url_name("Unknown-GPU") == "unknown_gpu_vllm"

    def test_custom_engine(self):
        assert gpu_url_name("T4", "llamacpp") == "t4_llamacpp"


class TestMakeUrl:
    def test_default(self):
        assert make_url("ws", "T4", "sess1") == "https://ws--llm-t4_vllm-v1.modal.run?s=sess1"

    def test_suffix(self):
        assert make_url("myws", "A100", "s2", suffix="prod") == "https://myws--llm-prod-a100_vllm-v1.modal.run?s=s2"

    def test_llamacpp(self):
        assert make_url("ws", "T4", "s1", engine="llamacpp") == "https://ws--llm-t4_llamacpp-v1.modal.run?s=s1"


class TestRecommendGpu:
    def test_none_params(self):
        assert recommend_gpu(None) == "T4"

    def test_tiny_model(self):
        assert recommend_gpu(0.5) == "T4"

    def test_small_model(self):
        assert recommend_gpu(1.0) == "T4"

    def test_medium_model(self):
        assert recommend_gpu(7.0) == "L4"

    def test_large_model(self):
        assert recommend_gpu(70.0) == "H100"

    def test_huge_model(self):
        assert recommend_gpu(100.0) == "H100"


class TestCheckGpuFit:
    def test_none_params(self):
        ok, msg, suggestion = check_gpu_fit(None, "T4")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_unknown_gpu(self):
        ok, msg, suggestion = check_gpu_fit(1.0, "Unknown")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_fits(self):
        ok, msg, suggestion = check_gpu_fit(1.0, "T4")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_does_not_fit(self):
        ok, msg, suggestion = check_gpu_fit(10.0, "T4")
        assert ok is False
        assert "T4" in msg
        assert "Suggested" in suggestion


class TestGpuTiers:
    def test_gpu_tiers_structure(self):
        assert len(GPU_TIERS) == 6
        for name, info in GPU_TIERS.items():
            assert "vram" in info
            assert "cost_per_hour" in info
            assert "rank" in info

    def test_gpu_tiers_ordered(self):
        ranks = [info["rank"] for info in GPU_TIERS.values()]
        assert ranks == [1, 2, 3, 4, 5, 6]

    def test_gpu_class_map(self):
        assert len(GPU_CLASS_MAP) == 6
        assert set(GPU_CLASS_MAP.keys()) == set(GPU_TIERS.keys())
