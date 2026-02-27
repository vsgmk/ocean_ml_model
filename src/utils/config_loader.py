"""
Configuration loader utilities.
Handles loading YAML configuration files.
"""

import logging
from pathlib import Path
from typing import Dict
import yaml

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Load and manage configuration files."""

    @staticmethod
    def load_yaml(config_path: str) -> Dict:
        """
        Load YAML configuration file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Configuration dictionary
        """
        config_path = Path(config_path).resolve()

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise ValueError("Invalid YAML structure")

        logger.info(f"Loaded config from {config_path}")
        return config

    @staticmethod
    def save_yaml(config: Dict, output_path: str):
        """
        Save configuration to YAML file.

        Args:
            config: Configuration dictionary
            output_path: Path to save configuration
        """
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            yaml.safe_dump(config, f, default_flow_style=False)

        logger.info(f"Saved config to {output_path}")
