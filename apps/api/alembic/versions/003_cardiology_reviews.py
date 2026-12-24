"""add cardiology_reviews table for side-by-side RF and ECG reconciliation

Revision ID: 003_cardiology_reviews
Revises: 002_add_model_key
Create Date: 2026-12-22 23:32:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "003_cardiology_reviews"
down_revision: Union[str, None] = "002_add_model_key"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "cardiology_reviews",
        sa.Column("review_id", sa.String(), nullable=False),
        sa.Column("patient_id", sa.String(), nullable=False),
        sa.Column("doctor_id", sa.String(), nullable=False),
        sa.Column("rf_assessment_id", sa.String(), nullable=True),
        sa.Column("ecg_assessment_id", sa.String(), nullable=True),
        sa.Column("rule_version", sa.String(), nullable=False),
        sa.Column("reconciliation_state", sa.String(), nullable=False),
        sa.Column("reconciliation_snapshot", sa.JSON(), nullable=False),
        sa.Column("clinician_first_mode", sa.Boolean(), nullable=False, server_default="0"),
        sa.Column("pre_reveal_impression", sa.Text(), nullable=True),
        sa.Column("resolution", sa.String(), nullable=False),
        sa.Column("comments", sa.Text(), nullable=True),
        sa.Column("review_status", sa.String(), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["doctor_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["ecg_assessment_id"], ["assessments.assessment_id"]),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.patient_id"]),
        sa.ForeignKeyConstraint(["rf_assessment_id"], ["assessments.assessment_id"]),
        sa.PrimaryKeyConstraint("review_id"),
    )
    op.create_index("ix_cardiology_reviews_patient_id", "cardiology_reviews", ["patient_id"], unique=False)
    op.create_index("ix_cardiology_reviews_doctor_id", "cardiology_reviews", ["doctor_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_cardiology_reviews_doctor_id", table_name="cardiology_reviews")
    op.drop_index("ix_cardiology_reviews_patient_id", table_name="cardiology_reviews")
    op.drop_table("cardiology_reviews")
