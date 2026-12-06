"""Tests for behavior driven by shared constants."""

import pytest

from metaculus_bot.constants import (
    BINARY_PROB_MAX,
    BINARY_PROB_MIN,
    DONATED_OPENROUTER_KEY_ENABLED_ENV,
    EXTREME_CALL_HIGH,
    EXTREME_CALL_LOW,
    THIN_PUBLISH_BINARY_CEIL,
    THIN_PUBLISH_BINARY_FLOOR,
    donated_openrouter_key_enabled,
    env_flag_enabled,
)


class TestEnvFlagEnabledDefaultKwarg:
    """Tests for the ``default`` keyword argument on ``env_flag_enabled``."""

    def test_unset_env_returns_default_true(self, monkeypatch):
        """When env var is unset, returns the provided default (True)."""
        monkeypatch.delenv("_TEST_FLAG_NONEXISTENT_XYZ", raising=False)
        assert env_flag_enabled("_TEST_FLAG_NONEXISTENT_XYZ", default=True) is True

    def test_unset_env_returns_default_false(self, monkeypatch):
        """When env var is unset and default=False, returns False."""
        monkeypatch.delenv("_TEST_FLAG_NONEXISTENT_XYZ", raising=False)
        assert env_flag_enabled("_TEST_FLAG_NONEXISTENT_XYZ", default=False) is False

    def test_unset_env_returns_false_when_no_default_specified(self, monkeypatch):
        """Backward compat: no default kwarg means default=False."""
        monkeypatch.delenv("_TEST_FLAG_NONEXISTENT_XYZ", raising=False)
        assert env_flag_enabled("_TEST_FLAG_NONEXISTENT_XYZ") is False

    def test_explicit_false_overrides_default_true(self, monkeypatch):
        """Explicit 'false' always returns False regardless of default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "false")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=True) is False

    def test_explicit_true_overrides_default_false(self, monkeypatch):
        """Explicit 'true' always returns True regardless of default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "true")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=False) is True

    def test_explicit_zero_overrides_default_true(self, monkeypatch):
        """'0' is falsy regardless of default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "0")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=True) is False

    def test_explicit_one_overrides_default_false(self, monkeypatch):
        """'1' is truthy regardless of default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "1")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=False) is True

    def test_empty_string_treated_as_unset(self, monkeypatch):
        """Empty string env var treated same as unset — returns default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=True) is True

    def test_unrecognized_value_returns_default(self, monkeypatch):
        """Garbage value falls through to default."""
        monkeypatch.setenv("_TEST_FLAG_XYZ", "maybe")
        assert env_flag_enabled("_TEST_FLAG_XYZ", default=True) is True


class TestDonatedOpenRouterKeyMasterSwitch:
    """Exercise the master switch for the Metaculus-donated OpenRouter key.

    Default ON keeps every Metaculus run unchanged; a Mantic run sets the env var false so
    the donated key (Metaculus's money, for Metaculus tournaments) is never spent on another
    platform. The setting's name is imported from the production configuration.
    """

    def test_unset_defaults_to_enabled(self, monkeypatch):
        monkeypatch.delenv(DONATED_OPENROUTER_KEY_ENABLED_ENV, raising=False)
        assert donated_openrouter_key_enabled() is True

    def test_empty_string_is_unset(self, monkeypatch):
        monkeypatch.setenv(DONATED_OPENROUTER_KEY_ENABLED_ENV, "")
        assert donated_openrouter_key_enabled() is True

    @pytest.mark.parametrize("raw", ["false", "0", "no", "FALSE"])
    def test_false_y_values_disable(self, monkeypatch, raw):
        monkeypatch.setenv(DONATED_OPENROUTER_KEY_ENABLED_ENV, raw)
        assert donated_openrouter_key_enabled() is False

    def test_explicit_true_enables(self, monkeypatch):
        monkeypatch.setenv(DONATED_OPENROUTER_KEY_ENABLED_ENV, "true")
        assert donated_openrouter_key_enabled() is True


class TestThinPublishBinaryFloor:
    """Keep the single-survivor floor aligned with the extreme-call band."""

    def test_floor_and_ceiling_alias_the_extreme_call_band(self):
        """The floor and ceiling share the band used to count extreme calls."""
        assert THIN_PUBLISH_BINARY_FLOOR == EXTREME_CALL_LOW
        assert THIN_PUBLISH_BINARY_CEIL == EXTREME_CALL_HIGH

    def test_floor_sits_strictly_inside_the_per_model_clamp(self):
        assert BINARY_PROB_MIN < THIN_PUBLISH_BINARY_FLOOR < THIN_PUBLISH_BINARY_CEIL < BINARY_PROB_MAX
