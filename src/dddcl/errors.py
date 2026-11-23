"""Exceptions shared across the package."""


class ConfigError(ValueError):
    """The experiment config is invalid (unknown dataset/strategy/optimizer, bad architecture file...)."""
