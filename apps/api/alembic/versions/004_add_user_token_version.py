"""add token_version and password_changed_at to users table for session invalidation

Revision ID: 004_add_user_token_version
Revises: 003_cardiology_reviews
Create Date: 2026-12-28 19:15:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "004_add_user_token_version"
down_revision: Union[str, None] = "003_cardiology_reviews"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _existing_columns(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if table_name not in inspector.get_table_names():
        return set()
    return {col["name"] for col in inspector.get_columns(table_name)}


def upgrade() -> None:
    cols = _existing_columns("users")
    if not cols:
        return
    if "token_version" not in cols:
        op.add_column(
            "users",
            sa.Column(
                "token_version",
                sa.Integer(),
                nullable=False,
                server_default="1",
            ),
        )
    if "password_changed_at" not in cols:
        op.add_column(
            "users",
            sa.Column(
                "password_changed_at",
                sa.DateTime(timezone=True),
                nullable=True,
            ),
        )


def downgrade() -> None:
    cols = _existing_columns("users")
    if not cols:
        return
    if "password_changed_at" in cols:
        op.drop_column("users", "password_changed_at")
    if "token_version" in cols:
        op.drop_column("users", "token_version")
