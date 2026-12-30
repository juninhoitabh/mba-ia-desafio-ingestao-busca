import os

from dotenv import load_dotenv


class ConfigError(Exception):
    pass


def load_settings(*names):
    load_dotenv()
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise ConfigError(f"Variáveis de ambiente ausentes: {', '.join(missing)}")
    return {name: os.environ[name] for name in names}
