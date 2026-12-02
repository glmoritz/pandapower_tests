"""Read-only Postgres access, used only by the scenario exporter (never by students)."""
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine

_HERE = os.path.dirname(os.path.abspath(__file__))


def db_params():
    load_dotenv(os.path.join(_HERE, "..", ".env"))
    return {
        "dbname": os.getenv("POSTGRES_DB_NAME", "duilio"),
        "user": os.getenv("POSTGRES_DB_USER", "root"),
        "password": os.environ["POSTGRES_DB_PASSWORD"],
        "host": os.environ["POSTGRES_DB_HOST"],
        "port": int(os.getenv("POSTGRES_DB_PORT", "5433")),
    }


def engine():
    d = db_params()
    return create_engine(
        f"postgresql://{d['user']}:{d['password']}@{d['host']}:{d['port']}/{d['dbname']}",
        connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=300000"},
    )
