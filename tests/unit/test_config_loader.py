"""Unit tests for ConfigLoader."""

import pytest

from platform.config_loader import ConfigLoader
from platform.models import PlatformConfig


@pytest.fixture
def loader():
    return ConfigLoader()


@pytest.fixture
def valid_yaml(tmp_path):
    content = """\
agents:
  - agent_id: researcher
    role: research
    system_prompt: "You are a research assistant."
    model: llama3
    tools:
      - web
      - rag
ollama:
  base_url: "http://localhost:11434"
rag:
  embedding_model: all-MiniLM-L6-v2
  top_k: 5
memory:
  db_host: localhost
  db_port: 5432
  token_limit: 4096
training:
  learning_rate: 0.00002
  epochs: 3
"""
    p = tmp_path / "config.yaml"
    p.write_text(content, encoding="utf-8")
    return str(p)


class TestConfigLoaderLoad:
    def test_load_valid_config(self, loader, valid_yaml):
        config = loader.load(valid_yaml)
        assert isinstance(config, PlatformConfig)
        assert len(config.agents) == 1
        assert config.agents[0].agent_id == "researcher"
        assert config.agents[0].model == "llama3"
        assert config.ollama.base_url == "http://localhost:11434"

    def test_load_missing_file(self, loader):
        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            loader.load("/nonexistent/path/config.yaml")

    def test_load_invalid_yaml_syntax(self, loader, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("agents:\n  - agent_id: [unterminated", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid YAML syntax"):
            loader.load(str(p))

    def test_load_empty_yaml(self, loader, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        config = loader.load(str(p))
        assert isinstance(config, PlatformConfig)
        assert config.agents == []

    def test_load_invalid_field_type(self, loader, tmp_path):
        content = """\
agents:
  - agent_id: 123
    role: research
    system_prompt: "prompt"
    model: llama3
memory:
  db_port: "not_a_number"
"""
        p = tmp_path / "bad_types.yaml"
        p.write_text(content, encoding="utf-8")
        # db_port should be int; pydantic may coerce "not_a_number" or fail
        with pytest.raises(ValueError, match="Configuration validation failed"):
            loader.load(str(p))

    def test_load_non_mapping_yaml(self, loader, tmp_path):
        p = tmp_path / "list.yaml"
        p.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected a mapping"):
            loader.load(str(p))

    def test_load_defaults_applied(self, loader, tmp_path):
        p = tmp_path / "minimal.yaml"
        p.write_text("{}", encoding="utf-8")
        config = loader.load(str(p))
        assert config.ollama.base_url == "http://localhost:11434"
        assert config.rag.top_k == 5
        assert config.memory.db_port == 5432


class TestConfigLoaderValidate:
    def test_validate_valid_config(self, loader, valid_yaml):
        config = loader.load(valid_yaml)
        errors = loader.validate(config)
        assert errors == []

    def test_validate_duplicate_agent_ids(self, loader):
        config = PlatformConfig(agents=[
            dict(agent_id="dup", role="r1", system_prompt="p1", model="m1"),
            dict(agent_id="dup", role="r2", system_prompt="p2", model="m2"),
        ])
        errors = loader.validate(config)
        assert any("Duplicate agent ID" in e for e in errors)

    def test_validate_empty_role(self, loader):
        config = PlatformConfig(agents=[
            dict(agent_id="a1", role="  ", system_prompt="p", model="m"),
        ])
        errors = loader.validate(config)
        assert any("empty role" in e for e in errors)

    def test_validate_empty_model(self, loader):
        config = PlatformConfig(agents=[
            dict(agent_id="a1", role="r", system_prompt="p", model="  "),
        ])
        errors = loader.validate(config)
        assert any("empty model" in e for e in errors)

    def test_validate_empty_config(self, loader):
        config = PlatformConfig()
        errors = loader.validate(config)
        assert errors == []

    def test_validate_bad_temperature(self, loader):
        config = PlatformConfig(agents=[
            dict(
                agent_id="a1", role="r", system_prompt="p", model="m",
                inference_params=dict(temperature=5.0),
            ),
        ])
        errors = loader.validate(config)
        assert any("temperature" in e for e in errors)

    def test_validate_negative_max_retries(self, loader):
        config = PlatformConfig(agents=[
            dict(
                agent_id="a1", role="r", system_prompt="p", model="m",
                max_retries=-1,
            ),
        ])
        errors = loader.validate(config)
        assert any("max_retries" in e for e in errors)
