"""add model_key to models table and allow multiple modalities per specialty

Revision ID: 002_add_model_key
Revises: 237eef4ef84c
Create Date: 2026-12-22 23:25:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "002_add_model_key"
down_revision: Union[str, None] = "237eef4ef84c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("models", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("model_key", sa.String(), nullable=False, server_default="default")
        )
        batch_op.drop_index("ix_models_specialty")
        batch_op.create_index("ix_models_specialty", ["specialty"], unique=False)
        batch_op.create_index("ix_models_model_key", ["model_key"], unique=False)
        batch_op.create_unique_constraint(
            "uq_models_specialty_model_key", ["specialty", "model_key"]
        )

    op.execute(
        """
        UPDATE models
        SET model_key = CASE specialty
            WHEN 'cardiology' THEN 'cardiology_clinical'
            WHEN 'pulmonology' THEN 'pulmonology_cxr'
            ELSE specialty || '_default'
        END
        WHERE model_key = 'default'
        """
    )


def downgrade() -> None:
    with op.batch_alter_table("models", schema=None) as batch_op:
        batch_op.drop_constraint("uq_models_specialty_model_key", type_="unique")
        batch_op.drop_index("ix_models_model_key")
        batch_op.drop_index("ix_models_specialty")
        batch_op.create_index("ix_models_specialty", ["specialty"], unique=True)
        batch_op.drop_column("model_key")
